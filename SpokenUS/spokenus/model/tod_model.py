# Derived from CosyVoice (https://github.com/FunAudioLLM/CosyVoice),
# Apache License 2.0, Copyright (c) 2024 Alibaba Inc. Modified for SpokenUS.
import logging
import threading
import time
import uuid
from contextlib import nullcontext
from typing import Generator, Optional

import numpy as np
import torch
from torch.nn import functional as F

PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def resolve_precision(requested: str, cuda_available: bool):
    """Return (precision to use, warning or None). Half precision needs a GPU."""
    if requested not in PRECISIONS:
        raise ValueError(f"Unknown precision {requested!r}; choose one of {sorted(PRECISIONS)}")
    if requested != "fp32" and not cuda_available:
        return "fp32", f"No CUDA device: precision {requested} is not available, running in float32"
    return requested, None


def autocast_context(device, enabled, dtype):
    if not enabled:
        return nullcontext()
    if torch.cuda.is_available() and torch.device(device).type == 'cuda':
        return torch.amp.autocast('cuda', dtype=dtype)
    return nullcontext()


def load_state_strict(module: torch.nn.Module, state: dict, what: str) -> None:
    """Load `state` into `module`; any missing, extra or misshapen entry is an error.

    The training counters `epoch` and `step` that checkpoints carry are ignored.
    """
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {key: value for key, value in state.items() if key not in ("epoch", "step")}
    expected = module.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatched = sorted(
        f"{key}: checkpoint {tuple(state[key].shape)}, model {tuple(expected[key].shape)}"
        for key in set(expected) & set(state) if state[key].shape != expected[key].shape
    )
    if missing or unexpected or mismatched:
        raise ValueError(
            f"The checkpoint does not fit the {what}. "
            f"Missing: {missing}. Unexpected: {unexpected}. Shape mismatch: {mismatched}.")
    module.load_state_dict(state, strict=True)


class TODModel:
    def __init__(
        self,
        llm: torch.nn.Module,
        flow: torch.nn.Module,
        hift: torch.nn.Module,
        precision: str = "fp32",
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.llm = llm
        self.flow = flow
        self.hift = hift
        self.autocast_dtype = PRECISIONS[precision]
        # NOTE must match the static chunk size the flow model was trained with
        self.token_hop_len = 25
        self.lock = threading.Lock()
        # per-turn state, keyed by a turn id
        self.tts_speech_token_dict = {}
        self.llm_end_dict = {}
        self.hift_cache_dict = {}
        self.text_tokens_dict = {}
        self.stage_timing_dict = {}
        self.llm_error_dict = {}

    def load(self, llm_model, flow_model, hift_model):
        load_state_strict(self.llm, torch.load(llm_model, map_location=self.device), "language model")
        self.llm.to(self.device).eval()

        load_state_strict(self.flow, torch.load(flow_model, map_location=self.device), "flow model")
        self.flow.to(self.device).eval()

        # A vocoder checkpoint saved from GAN training also holds the discriminator
        # and prefixes generator weights with "generator.".
        hift_state = torch.load(hift_model, map_location=self.device)
        if isinstance(hift_state, dict) and "state_dict" in hift_state:
            hift_state = hift_state["state_dict"]
        hift_state = {
            key.replace('generator.', ''): value for key, value in hift_state.items()
            if not key.startswith("discriminator.")
        }
        load_state_strict(self.hift, hift_state, "vocoder")
        self.hift.to(self.device).eval()

    def token2wav(self, token, prompt_token, prompt_feat, embedding, token_offset, uuid, stream=False, finalize=False, speed=1.0):
        with autocast_context(self.device, self.autocast_dtype is not None, self.autocast_dtype or torch.float32):
            tts_mel, _ = self.flow.inference(token=token.to(self.device, dtype=torch.int32),
                                             token_len=torch.tensor([token.shape[1]], dtype=torch.int32).to(self.device),
                                             prompt_token=prompt_token.to(self.device),
                                             prompt_token_len=torch.tensor([prompt_token.shape[1]], dtype=torch.int32).to(self.device),
                                             prompt_feat=prompt_feat.to(self.device),
                                             prompt_feat_len=torch.tensor([prompt_feat.shape[1]], dtype=torch.int32).to(self.device),
                                             embedding=embedding.to(self.device),
                                             streaming=stream,
                                             finalize=finalize)
            tts_mel = tts_mel[:, :, token_offset * self.flow.token_mel_ratio:]
            if self.hift_cache_dict[uuid] is not None:
                hift_cache_mel = self.hift_cache_dict[uuid]['mel']
                tts_mel = torch.concat([hift_cache_mel, tts_mel], dim=2)
                self.hift_cache_dict[uuid]['mel'] = tts_mel
            else:
                self.hift_cache_dict[uuid] = {'mel': tts_mel, 'speech_offset': 0}
            if speed != 1.0:
                assert token_offset == 0 and finalize is True, 'speed change only support non-stream inference mode'
                tts_mel = F.interpolate(tts_mel, size=int(tts_mel.shape[2] / speed), mode='linear')
            tts_speech, _ = self.hift.inference(speech_feat=tts_mel, finalize=finalize)
            tts_speech = tts_speech[:, self.hift_cache_dict[uuid]['speech_offset']:]
            self.hift_cache_dict[uuid]['speech_offset'] += tts_speech.shape[1]
        return tts_speech

    def llm_job_text_first(self, text, prompt_text, prompt_speech_token, embedding, this_uuid, history_speech_token=None, history_turns=None, skip_text=False):
        """Run the language model for one turn: transcript tokens first, then speech tokens."""
        stage_timing = {
            "pre_scripting_start_time": time.perf_counter(),
        }
        with self.lock:
            self.stage_timing_dict[this_uuid] = stage_timing

        text_tokens = []
        with autocast_context(self.device, self.autocast_dtype is not None, self.autocast_dtype or torch.float32):
            if history_speech_token is not None:
                history_len = torch.tensor([history_speech_token.shape[1]], dtype=torch.int32).to(self.device)
                history_speech_token = history_speech_token.to(self.device)
            else:
                history_len = None

            for mode, token in self.llm.inference_text_first(
                text.to(self.device),
                torch.tensor([text.shape[1]], dtype=torch.int32).to(self.device),
                prompt_text.to(self.device),
                torch.tensor([prompt_text.shape[1]], dtype=torch.int32).to(self.device),
                prompt_speech_token.to(self.device),
                torch.tensor([prompt_speech_token.shape[1]], dtype=torch.int32).to(self.device),
                embedding.to(self.device),
                uuid=this_uuid,
                history_speech_token=history_speech_token,
                history_speech_token_len=history_len,
                history_turns=history_turns,
                skip_text=skip_text,
            ):
                if mode == 'text':
                    if "first_text_token_time" not in stage_timing:
                        stage_timing["first_text_token_time"] = time.perf_counter()
                    text_tokens.append(token)
                elif mode == 'speech':
                    now = time.perf_counter()
                    if "pre_scripting_end_time" not in stage_timing:
                        stage_timing["pre_scripting_end_time"] = now
                    if "first_speech_token_time" not in stage_timing:
                        stage_timing["first_speech_token_time"] = now
                    with self.lock:
                        if this_uuid not in self.tts_speech_token_dict:
                            return  # the caller gave up on this turn
                        self.tts_speech_token_dict[this_uuid].append(token)

        if "pre_scripting_end_time" not in stage_timing:
            stage_timing["pre_scripting_end_time"] = time.perf_counter()
        stage_timing["speech_token_generation_end_time"] = time.perf_counter()

        with self.lock:
            if this_uuid in self.llm_end_dict:
                self.llm_end_dict[this_uuid] = True
                self.text_tokens_dict[this_uuid] = text_tokens

    def _finished_stage_timing(self, this_uuid):
        stage_timing = dict(self.stage_timing_dict.get(this_uuid, {}))
        stage_timing["audio_finalize_end_time"] = time.perf_counter()
        if (
            "pre_scripting_start_time" in stage_timing
            and "pre_scripting_end_time" in stage_timing
        ):
            stage_timing["pre_scripting_latency_sec"] = (
                stage_timing["pre_scripting_end_time"]
                - stage_timing["pre_scripting_start_time"]
            )
        if "pre_scripting_end_time" in stage_timing:
            stage_timing["speaking_latency_sec"] = (
                stage_timing["audio_finalize_end_time"]
                - stage_timing["pre_scripting_end_time"]
            )
        return stage_timing

    def _forget_turn(self, this_uuid):
        with self.lock:
            self.tts_speech_token_dict.pop(this_uuid, None)
            self.llm_end_dict.pop(this_uuid, None)
            self.hift_cache_dict.pop(this_uuid, None)
            self.text_tokens_dict.pop(this_uuid, None)
            self.stage_timing_dict.pop(this_uuid, None)
            self.llm_error_dict.pop(this_uuid, None)

    def _raise_llm_failure(self, this_uuid):
        error = self.llm_error_dict.get(this_uuid)
        if error is not None:
            raise RuntimeError("The language model failed while generating the turn") from error

    def tts_text_first(
        self,
        text: torch.Tensor,
        flow_embedding: torch.Tensor,
        llm_embedding: torch.Tensor,
        prompt_text: torch.Tensor = None,
        llm_prompt_speech_token: torch.Tensor = None,
        flow_prompt_speech_token: torch.Tensor = None,
        prompt_speech_feat: torch.Tensor = None,
        stream: bool = False,
        speed: float = 1.0,
        history_speech_token: torch.Tensor = None,
        history_turns: Optional[list] = None,
        skip_text: bool = False,
        **kwargs
    ) -> Generator:
        """
        Generate the next user turn: transcript tokens, then speech.

        Args:
            text: context tokens (system prompt, goal, profile)
            flow_embedding: speaker embedding for the flow model
            llm_embedding: speaker embedding for the language model (unused by it)
            flow_prompt_speech_token, prompt_speech_feat: reference voice for the flow model
            history_turns: the dialogue so far, one dict per turn
            stream: yield audio in chunks while the language model is still generating
        """
        if prompt_text is None:
            prompt_text = torch.zeros(1, 0, dtype=torch.int32)
        if llm_prompt_speech_token is None:
            llm_prompt_speech_token = torch.zeros(1, 0, dtype=torch.int32)
        if flow_prompt_speech_token is None:
            flow_prompt_speech_token = torch.zeros(1, 0, dtype=torch.int32)
        if prompt_speech_feat is None:
            prompt_speech_feat = torch.zeros(1, 0, 80)

        this_uuid = str(uuid.uuid1())

        with self.lock:
            self.tts_speech_token_dict[this_uuid] = []
            self.llm_end_dict[this_uuid] = False
            self.hift_cache_dict[this_uuid] = None
            self.text_tokens_dict[this_uuid] = []
            self.stage_timing_dict[this_uuid] = {}

        def llm_job():
            try:
                self.llm_job_text_first(
                    text, prompt_text, llm_prompt_speech_token, llm_embedding, this_uuid,
                    history_speech_token, history_turns, skip_text)
            except BaseException as error:
                with self.lock:
                    waiting = this_uuid in self.llm_end_dict
                    if waiting:
                        self.llm_error_dict[this_uuid] = error
                        self.llm_end_dict[this_uuid] = True
                if not waiting:
                    logging.error("The language model failed after its turn was given up: %r", error)

        p = threading.Thread(target=llm_job)
        p.start()

        try:
            if stream:
                token_offset = 0
                prompt_token_pad = int(
                    np.ceil(flow_prompt_speech_token.shape[1] / self.token_hop_len) *
                    self.token_hop_len - flow_prompt_speech_token.shape[1]
                )

                while True:
                    time.sleep(0.1)
                    this_token_hop_len = self.token_hop_len + prompt_token_pad if token_offset == 0 else self.token_hop_len

                    if len(self.tts_speech_token_dict[this_uuid]) - token_offset >= this_token_hop_len + self.flow.pre_lookahead_len:
                        this_tts_speech_token = torch.tensor(
                            self.tts_speech_token_dict[this_uuid][:token_offset + this_token_hop_len + self.flow.pre_lookahead_len]
                        ).unsqueeze(dim=0)

                        this_tts_speech = self.token2wav(
                            token=this_tts_speech_token,
                            prompt_token=flow_prompt_speech_token,
                            prompt_feat=prompt_speech_feat,
                            embedding=flow_embedding,
                            token_offset=token_offset,
                            uuid=this_uuid,
                            stream=stream,
                            finalize=False
                        )
                        token_offset += this_token_hop_len
                        yield {'tts_speech': this_tts_speech.cpu()}

                    if self.llm_end_dict[this_uuid] and len(self.tts_speech_token_dict[this_uuid]) - token_offset < this_token_hop_len + self.flow.pre_lookahead_len:
                        break

                p.join()
                self._raise_llm_failure(this_uuid)

                this_tts_speech_token = torch.tensor(self.tts_speech_token_dict[this_uuid]).unsqueeze(dim=0)
                this_tts_speech = self.token2wav(
                    token=this_tts_speech_token,
                    prompt_token=flow_prompt_speech_token,
                    prompt_feat=prompt_speech_feat,
                    embedding=flow_embedding,
                    token_offset=token_offset,
                    uuid=this_uuid,
                    finalize=True
                )
            else:
                p.join()
                self._raise_llm_failure(this_uuid)
                this_tts_speech_token = torch.tensor(self.tts_speech_token_dict[this_uuid]).unsqueeze(dim=0)
                this_tts_speech = self.token2wav(
                    token=this_tts_speech_token,
                    prompt_token=flow_prompt_speech_token,
                    prompt_feat=prompt_speech_feat,
                    embedding=flow_embedding,
                    token_offset=0,
                    uuid=this_uuid,
                    finalize=True,
                    speed=speed
                )

            yield {
                'tts_speech': this_tts_speech.cpu(),
                'text_tokens': self.text_tokens_dict.get(this_uuid, []),
                'stage_timing': self._finished_stage_timing(this_uuid),
            }

        finally:
            self._forget_turn(this_uuid)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.current_stream().synchronize()
