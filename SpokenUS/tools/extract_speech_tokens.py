#!/usr/bin/env python3
"""
Extract speech tokens for every turn of a dialogue JSONL file, on CPU.

    python tools/extract_speech_tokens.py --input dialogues.jsonl --output with_tokens.jsonl \
        --onnx_path $SPOKENUS_COSYVOICE3_DIR/speech_tokenizer_v3.onnx --audio_base_dir . --resume

Each turn's `audio_path` is tokenized with the CosyVoice3 speech tokenizer and
stored as `speech_token`. With --resume, non-empty tokens already present in
the output file are reused. Audio that is missing or longer than 30 seconds gets
an empty token list (and a warning); such turns are filtered out later by the
training pipeline. A file that exists but cannot be decoded stops the run.
"""

import argparse
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import onnxruntime
import soundfile
import torch
import torchaudio
import whisper
from tqdm import tqdm

_ort_session = None
_audio_base_dir = None


def init_worker(onnx_path: str, audio_base_dir: Optional[str]):
    global _ort_session, _audio_base_dir

    torch.set_num_threads(1)
    _audio_base_dir = Path(audio_base_dir) if audio_base_dir else None

    option = onnxruntime.SessionOptions()
    option.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    option.intra_op_num_threads = 1
    option.log_severity_level = 3

    _ort_session = onnxruntime.InferenceSession(
        onnx_path,
        sess_options=option,
        providers=["CPUExecutionProvider"],
    )


def iter_dialogues(input_path: Path) -> Iterator[Dict[str, Any]]:
    with input_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    logging.warning("Skipping invalid JSONL line in %s", input_path)


def iter_dialogue_pairs(
    input_path: Path,
    existing_output_path: Optional[Path] = None,
) -> Iterator[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
    existing_iter = iter_dialogues(existing_output_path) if existing_output_path and existing_output_path.exists() else iter(())
    next_existing = next(existing_iter, None)

    for dialogue in iter_dialogues(input_path):
        existing_dialogue = None
        if next_existing is not None and next_existing.get("dialogue_id") == dialogue.get("dialogue_id"):
            existing_dialogue = next_existing
            next_existing = next(existing_iter, None)
        yield dialogue, existing_dialogue


def resolve_audio_path(audio_path: str) -> Path:
    path = Path(audio_path)
    if path.is_absolute():
        return path
    if _audio_base_dir is None:
        return path
    return _audio_base_dir / path


def extract_speech_token(audio_path: str) -> list[int]:
    path = resolve_audio_path(audio_path)
    if not path.exists():
        logging.warning("Audio file not found, no speech tokens: %s", path)
        return []

    # A file that is there but cannot be decoded stops the run: an empty token
    # list would silently drop the dialogue from training.
    try:
        samples, sample_rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    except Exception as error:
        raise RuntimeError(f"Could not read audio file {path}: {error}") from error
    audio = torch.from_numpy(samples.T).mean(dim=0, keepdim=True)

    if sample_rate != 16000:
        audio = torchaudio.functional.resample(audio, sample_rate, 16000)

    if audio.shape[1] / 16000 > 30:
        logging.warning("Audio longer than 30 s, no speech tokens: %s", path)
        return []

    feat = whisper.log_mel_spectrogram(audio, n_mels=128)
    if feat.dim() == 2:
        feat = feat.unsqueeze(0)

    return _ort_session.run(
        None,
        {
            _ort_session.get_inputs()[0].name: feat.numpy(),
            _ort_session.get_inputs()[1].name: np.array([feat.shape[-1]], dtype=np.int32),
        },
    )[0].flatten().tolist()



def merge_existing_dialogue(
    dialogue_json: Dict[str, Any],
    existing_dialogue: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    result = dialogue_json.copy()
    turns = []
    existing_turns = existing_dialogue.get("turns", []) if existing_dialogue else []

    for turn_idx, turn in enumerate(dialogue_json.get("turns", [])):
        turn_data = turn.copy()
        turn_data.setdefault("speech_token", [])
        existing_turn = existing_turns[turn_idx] if turn_idx < len(existing_turns) else None

        if existing_turn:
            existing_tokens = existing_turn.get("speech_token", [])
            if existing_tokens:
                turn_data["speech_token"] = existing_tokens

        turns.append(turn_data)

    result["turns"] = turns
    return result


def process_single_dialogue(
    dialogue_json: Dict[str, Any],
    existing_dialogue: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    merged_dialogue = merge_existing_dialogue(dialogue_json, existing_dialogue)
    turns = merged_dialogue.get("turns", [])
    processed_turns = []

    for turn in turns:
        turn_data = turn.copy()
        audio_path = turn.get("audio_path", "")

        speech_token = turn.get("speech_token", [])
        if (not speech_token) and audio_path:
            speech_token = extract_speech_token(audio_path)

        turn_data["speech_token"] = speech_token

        processed_turns.append(turn_data)

    result = merged_dialogue.copy()
    result["turns"] = processed_turns
    return result


def process_dialogue_pair(args: Tuple[Dict[str, Any], Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    dialogue_json, existing_dialogue = args
    return process_single_dialogue(dialogue_json, existing_dialogue)


def count_dialogues(input_path: Path) -> int:
    total = 0
    with input_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                total += 1
    return total


def process_dialogues(
    dialogue_pairs: Iterable[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]],
    output_path: Path,
    total_dialogues: int,
    onnx_path: str,
    audio_base_dir: Optional[str],
    num_workers: int,
    resume: bool,
):
    ctx = torch.multiprocessing.get_context("fork")
    temp_output_path = output_path.with_suffix(output_path.suffix + ".resume_tmp") if resume and output_path.exists() else output_path
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=ctx,
        initializer=init_worker,
        initargs=(onnx_path, audio_base_dir),
    ) as executor:
        with temp_output_path.open("w", encoding="utf-8") as fout:
            for result in tqdm(
                executor.map(process_dialogue_pair, dialogue_pairs, chunksize=1),
                total=total_dialogues,
                desc="Processing dialogues",
            ):
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")

    if temp_output_path != output_path:
        temp_output_path.replace(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--onnx_path", required=True)
    parser.add_argument("--audio_base_dir", default=".")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_dialogues = count_dialogues(input_path)
    logging.info("Input: %s", input_path)
    logging.info("Output: %s", output_path)
    logging.info("Dialogues: %d", total_dialogues)
    logging.info("Workers: %d", args.num_workers)
    logging.info("Resume: %s", args.resume)

    process_dialogues(
        dialogue_pairs=iter_dialogue_pairs(input_path, output_path if args.resume else None),
        output_path=output_path,
        total_dialogues=total_dialogues,
        onnx_path=args.onnx_path,
        audio_base_dir=args.audio_base_dir,
        num_workers=args.num_workers,
        resume=args.resume,
    )

    logging.info("Done: %s", output_path)


if __name__ == "__main__":
    main()
