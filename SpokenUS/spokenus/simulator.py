# Derived from CosyVoice (https://github.com/FunAudioLLM/CosyVoice),
# Apache License 2.0, Copyright (c) 2024 Alibaba Inc. Modified for SpokenUS.
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Union

import torch
from hyperpyyaml import load_hyperpyyaml

from spokenus import turn_taking
from spokenus.data.processor import format_goal
from spokenus.model.tod_model import TODModel, autocast_context, resolve_precision
from spokenus.prompts import build_context
from spokenus.settings import TEXT_SAMPLINGS, require_path, text_sampling_from_env

INFERENCE_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "inference.yaml"


class TODSimulator:
    """
    Args:
        llm_path: SpokenUS checkpoint (default: SPOKENUS_LLM)
        model_dir: folder with flow.pt and hift.pt (default: SPOKENUS_MODEL_DIR)
        cosyvoice3_dir: folder with campplus.onnx, speech_tokenizer_v3.onnx and
            spk2info.pt (default: SPOKENUS_COSYVOICE3_DIR)
        stage1_dir: Stage 1 model and tokenizer folder (default: SPOKENUS_STAGE1_DIR)
        precision: 'bf16', 'fp16' or 'fp32'. Half precision needs a GPU.
        text_sampling: 'nucleus' or 'ras' (default: SPOKENUS_TEXT_SAMPLING, else 'nucleus')
        device: torch device for the models (default: cuda if available)
    """

    def __init__(
        self,
        llm_path: Optional[str] = None,
        model_dir: Optional[str] = None,
        cosyvoice3_dir: Optional[str] = None,
        stage1_dir: Optional[str] = None,
        precision: str = "bf16",
        device: Optional[str] = None,
        text_sampling: Optional[str] = None,
    ):
        # Resolve every setting before loading anything, so a wrong one fails fast.
        self.text_sampling = text_sampling or text_sampling_from_env()
        if self.text_sampling not in TEXT_SAMPLINGS:
            raise ValueError(f"Unknown text_sampling {self.text_sampling!r}; choose one of {TEXT_SAMPLINGS}")
        precision, warning = resolve_precision(precision, torch.cuda.is_available())
        if warning:
            logging.warning(warning)
        self.precision = precision
        llm_path = Path(llm_path) if llm_path else require_path("SPOKENUS_LLM")
        model_dir = Path(model_dir) if model_dir else require_path("SPOKENUS_MODEL_DIR")
        cosyvoice3_dir = Path(cosyvoice3_dir) if cosyvoice3_dir else require_path("SPOKENUS_COSYVOICE3_DIR")
        stage1_dir = Path(stage1_dir) if stage1_dir else require_path("SPOKENUS_STAGE1_DIR")
        files = {
            "checkpoint": (llm_path, "SPOKENUS_LLM (or llm_path)"),
            "flow model": (model_dir / "flow.pt", "SPOKENUS_MODEL_DIR (or model_dir)"),
            "vocoder": (model_dir / "hift.pt", "SPOKENUS_MODEL_DIR (or model_dir)"),
            "speaker encoder": (cosyvoice3_dir / "campplus.onnx", "SPOKENUS_COSYVOICE3_DIR (or cosyvoice3_dir)"),
            "speech tokenizer": (cosyvoice3_dir / "speech_tokenizer_v3.onnx",
                                 "SPOKENUS_COSYVOICE3_DIR (or cosyvoice3_dir)"),
            "Stage 1 model": (stage1_dir / "config.json", "SPOKENUS_STAGE1_DIR (or stage1_dir)"),
        }
        for what, (path, setting) in files.items():
            if not path.is_file():
                raise FileNotFoundError(f"The {what} was not found at {path}; check {setting}")

        # Imported here so that settings errors do not depend on the audio stack.
        from spokenus.vendor.cosyvoice.cli.frontend import CosyVoiceFrontEnd

        with open(INFERENCE_CONFIG, 'r') as f:
            configs = load_hyperpyyaml(f, overrides={'stage1_dir': str(stage1_dir)})

        self.tokenizer = configs['tokenizer']
        self.frontend = CosyVoiceFrontEnd(
            lambda: self.tokenizer,
            configs['feat_extractor'],
            str(files["speaker encoder"][0]),
            str(files["speech tokenizer"][0]),
            str(cosyvoice3_dir / "spk2info.pt"),
            configs['allowed_special']
        )
        self.sample_rate = configs['sample_rate']

        if self.text_sampling == "ras":
            # The speech sampler is used for the transcript too.
            configs['llm'].text_sampling = None
        self.model = TODModel(configs['llm'], configs['flow'], configs['hift'], precision=precision, device=device)
        self.model.load(str(llm_path), str(files["flow model"][0]), str(files["vocoder"][0]))

    def format_system_prompt(self, goal: Union[str, Dict[str, Any]], profile: str) -> str:
        """The text context: system prompt, goal and profile."""
        goal_str = format_goal(goal) if isinstance(goal, dict) else goal
        return build_context(goal_str, profile)

    def extract_speech_token(self, audio_path: str):
        """Speech tokens of an audio file: (tokens of shape (1, T), length)."""
        return self.frontend._extract_speech_token(audio_path)

    def _prepare_history_turns(self, history: List[Dict[str, Any]]) -> List[Dict]:
        """
        Turn the dialogue history into model input.

        Each turn has 'role' ('user' or 'assistant') and its speech, either as
        'speech_token' (list or tensor) or as 'audio' (path to a file). A user
        turn also carries its transcript, as 'text_token' or 'text'.
        """
        history_turns = []

        for turn in history:
            role = turn.get('role', 'user')
            turn_data = {'role': role}

            if 'speech_token' in turn:
                tokens = turn['speech_token']
                if isinstance(tokens, list):
                    tokens = torch.tensor(tokens, dtype=torch.int32)
                elif isinstance(tokens, torch.Tensor):
                    tokens = tokens.to(torch.int32)
                turn_data['speech_token'] = tokens.flatten()

            elif 'audio' in turn:
                tokens, _ = self.extract_speech_token(turn['audio'])
                turn_data['speech_token'] = tokens.flatten()

            else:
                logging.warning(f"Turn missing speech_token or audio: {turn.get('role', 'unknown')}")
                continue

            # User turns carry their transcript, as in training.
            if role == 'user':
                if 'text_token' in turn:
                    text_token = turn['text_token']
                    if isinstance(text_token, torch.Tensor):
                        text_token = text_token.tolist()
                    turn_data['text_token'] = text_token
                elif 'text' in turn and turn['text']:
                    turn_data['text_token'] = self.tokenizer.encode(turn['text'], allowed_special='all')
                else:
                    turn_data['text_token'] = []
            else:
                # Assistant turns are speech only.
                turn_data['text_token'] = []

            history_turns.append(turn_data)

        return history_turns

    def _prepare_model_input(
        self,
        goal: Union[str, Dict[str, Any]],
        profile: str,
        history: List[Dict[str, Any]],
        prompt_wav: Optional[str] = None,
        flow_embedding: Optional[torch.Tensor] = None,
        llm_embedding: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # The voice of the turn comes from a reference recording or from the flow
        # model's speaker embedding given directly. Generating with neither would
        # silently use an all-zero speaker, so it is refused.
        if flow_embedding is None and llm_embedding is not None:
            raise ValueError("Speaker embeddings need 'flow_embedding', the speaker of the generated speech; "
                             "'llm_embedding' alone does not set the voice")
        if flow_embedding is None:
            if not prompt_wav:
                raise ValueError(
                    "No reference voice: pass prompt_wav (a recording of the speaker) or speaker embeddings")
            if not os.path.isfile(prompt_wav):
                raise FileNotFoundError(
                    f"Reference voice file not found: {prompt_wav}; check SPOKENUS_PROMPT_WAV (or prompt_wav)")

        system_prompt = self.format_system_prompt(goal, profile)
        text_tokens = self.tokenizer.encode(system_prompt, allowed_special='all')
        text = torch.tensor([text_tokens], dtype=torch.int32)

        history_turns = self._prepare_history_turns(history)

        if flow_embedding is not None:
            llm_embedding = llm_embedding if llm_embedding is not None else torch.zeros(1, 192)
            prompt_speech_feat = torch.zeros(1, 0, 80)
            flow_prompt_speech_token = torch.zeros(1, 0, dtype=torch.int32)
            llm_prompt_speech_token = torch.zeros(1, 0, dtype=torch.int32)
        else:
            model_input = self.frontend.frontend_zero_shot(
                '',  # No TTS text
                '',  # No prompt text
                prompt_wav,
                self.sample_rate,
                ''
            )
            flow_embedding = model_input.get('flow_embedding', torch.zeros(1, 192))
            llm_embedding = model_input.get('llm_embedding', torch.zeros(1, 192))
            prompt_speech_feat = model_input.get('prompt_speech_feat', torch.zeros(1, 0, 80))
            flow_prompt_speech_token = model_input.get('flow_prompt_speech_token', torch.zeros(1, 0, dtype=torch.int32))
            llm_prompt_speech_token = model_input.get('llm_prompt_speech_token', torch.zeros(1, 0, dtype=torch.int32))

        return {
            'text': text,
            'prompt_text': torch.zeros(1, 0, dtype=torch.int32),
            'llm_prompt_speech_token': llm_prompt_speech_token,
            'flow_prompt_speech_token': flow_prompt_speech_token,
            'prompt_speech_feat': prompt_speech_feat,
            'flow_embedding': flow_embedding,
            'llm_embedding': llm_embedding,
            'history_turns': history_turns,
        }

    def listen(
        self,
        goal: Union[str, Dict[str, Any]],
        profile: str,
        history: List[Dict[str, Any]],
        assistant_audio: Optional[str] = None,
        assistant_speech_token: Optional[Union[List[int], torch.Tensor]] = None,
        window: int = turn_taking.WINDOW,
        turn_end_threshold: float = turn_taking.TURN_END_THRESHOLD,
        barge_in_threshold: float = turn_taking.BARGE_IN_THRESHOLD,
    ) -> Dict[str, Any]:
        """
        Listening Mode: follow an incoming assistant turn and decide when to speak.

        The assistant turn is given as a recording or as speech tokens. Returns:
        - 'decision': 'turn_end', 'barge_in', or 'listen' if the user stays silent
        - 'frame': index of the speech token at which the decision fires (None for 'listen')
        - 'probs': (T, 3) tensor of listen, turn-end and barge-in probabilities per token
        """
        if assistant_speech_token is None:
            if not assistant_audio:
                raise ValueError("No assistant turn: pass assistant_audio or assistant_speech_token")
            assistant_speech_token, _ = self.extract_speech_token(assistant_audio)
        text = torch.tensor(
            [self.tokenizer.encode(self.format_system_prompt(goal, profile), allowed_special='all')],
            dtype=torch.int32)
        probs = self._turn_taking_probs(text, assistant_speech_token, self._prepare_history_turns(history))
        decision, frame = turn_taking.first_decision(probs, window, turn_end_threshold, barge_in_threshold)
        return {"decision": decision, "frame": frame, "probs": probs}

    def listen_stream(
        self,
        goal: Union[str, Dict[str, Any]],
        profile: str,
        history: List[Dict[str, Any]],
        assistant_speech_tokens: Iterable[int],
        window: int = turn_taking.WINDOW,
        turn_end_threshold: float = turn_taking.TURN_END_THRESHOLD,
        barge_in_threshold: float = turn_taking.BARGE_IN_THRESHOLD,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Listening Mode on a live assistant turn: speech tokens are taken from an
        iterable as they arrive, and reading stops at the first decision.

        Yields one dictionary per token with 'frame', 'probs' (3,) and 'decision'
        ('listen', 'turn_end' or 'barge_in'). The last one carries the decision
        that ended the listening, or 'listen' if the turn ran out first.
        """
        text = torch.tensor(
            [self.tokenizer.encode(self.format_system_prompt(goal, profile), allowed_special='all')],
            dtype=torch.int32)
        device = self.model.device
        dtype = self.model.autocast_dtype
        decider = turn_taking.Decider(window, turn_end_threshold, barge_in_threshold)
        stream = self.model.llm.stream_interrupt(
            text.to(device), assistant_speech_tokens, history_turns=self._prepare_history_turns(history))
        frame = 0
        while True:
            with autocast_context(device, dtype is not None, dtype or torch.float32):
                probs = next(stream, None)
            if probs is None:
                return
            probs = probs.float().cpu()
            decision = decider.update(probs)
            yield {"frame": frame, "probs": probs, "decision": decision}
            if decision != "listen":
                return
            frame += 1

    def _turn_taking_probs(self, text, assistant_speech_token, history_turns) -> torch.Tensor:
        tokens = torch.as_tensor(assistant_speech_token, dtype=torch.long).reshape(1, -1)
        device = self.model.device
        dtype = self.model.autocast_dtype
        with autocast_context(device, dtype is not None, dtype or torch.float32):
            probs = self.model.llm.inference_interrupt(
                text.to(device), tokens.to(device), history_turns=history_turns)
        return probs.float().cpu()

    def _listen_to_last_turn(self, text, history_turns) -> Optional[Dict[str, Any]]:
        """Decide on the last assistant turn; on a barge-in, keep only what was heard of it."""
        if not history_turns or history_turns[-1]['role'] != 'assistant':
            return None
        last = history_turns[-1]
        probs = self._turn_taking_probs(text, last['speech_token'], history_turns[:-1])
        decision, frame = turn_taking.first_decision(probs)
        if decision == "barge_in":
            last['speech_token'] = last['speech_token'][:frame + 1]
        return {"decision": decision, "frame": frame}

    def simulate_text_then_speech(
        self,
        goal: Union[str, Dict[str, Any]],
        profile: str,
        history: List[Dict[str, Any]],
        prompt_wav: Optional[str] = None,
        flow_embedding: Optional[torch.Tensor] = None,
        llm_embedding: Optional[torch.Tensor] = None,
        stream: bool = False,
        speed: float = 1.0,
        skip_text: bool = False,
        listening: bool = False,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Generate the next user turn: its transcript first, then its speech.

        Yields dictionaries with:
        - 'tts_speech': generated audio tensor
        - 'text_tokens': transcript token ids (in the final item)
        - 'text_response': decoded transcript (in the final item)
        - 'stage_timing': timestamps of the listening, pre-scripting and speaking stages
        - 'listening': with listening=True, the decision on the last assistant turn

        With listening=True the last assistant turn goes through Listening Mode
        first (see `listen`). On a barge-in the user starts speaking at that
        point: only the part of the assistant turn heard so far stays in context.
        """
        logging.info(f'Simulating turn (text-first) with {len(history)} history turns')
        turn_start_time = time.perf_counter()

        model_input = self._prepare_model_input(
            goal,
            profile,
            history,
            prompt_wav=prompt_wav,
            flow_embedding=flow_embedding,
            llm_embedding=llm_embedding,
        )
        listening_end_time = time.perf_counter()

        start_time = time.time()
        model_input = dict(model_input)
        history_turns = model_input.pop("history_turns", None)
        if listening:
            heard = self._listen_to_last_turn(model_input["text"], history_turns)
            listening_end_time = time.perf_counter()
        for output in self.model.tts_text_first(
            **model_input,
            stream=stream,
            speed=speed,
            skip_text=skip_text,
            history_turns=history_turns,
        ):
            speech_len = output['tts_speech'].shape[1] / self.sample_rate
            rtf = (time.time() - start_time) / speech_len if speech_len > 0 else 0
            logging.info(f'Generated speech: {speech_len:.2f}s, RTF: {rtf:.2f}')

            if 'text_tokens' in output and output['text_tokens']:
                try:
                    text_response = self.tokenizer.decode(output['text_tokens'])
                    output['text_response'] = text_response
                    logging.info(f'Generated text: {text_response}')
                except Exception as e:
                    logging.warning(f'Failed to decode text tokens: {e}')

            stage_timing = dict(output.get("stage_timing") or {})
            stage_timing["listening_start_time"] = turn_start_time
            stage_timing["listening_end_time"] = listening_end_time
            stage_timing["listening_latency_sec"] = (
                listening_end_time - turn_start_time
            )
            output["stage_timing"] = stage_timing
            if listening:
                output["listening"] = heard

            yield output
            start_time = time.time()

    def __call__(self, goal, profile, history, **kwargs):
        return self.simulate_text_then_speech(goal, profile, history, **kwargs)
