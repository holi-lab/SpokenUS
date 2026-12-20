#!/usr/bin/env python3
"""
Build the Stage 2 training parquet from a dialogue JSONL file with speech tokens.

    python tools/prepare_tod_parquet.py --input with_tokens.jsonl --output train.parquet \
        --tokenizer_path $SPOKENUS_STAGE1_DIR --emotion

The input comes from tools/extract_speech_tokens.py. The context (system
prompt, goal, profile) and every transcript are tokenized here, with the
Stage 1 tokenizer, so training reads token ids only.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Any
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from spokenus.data.processor import (  # noqa: E402
    tod_json_to_samples,
    tod_tokenize,
    format_user_profile
)
from spokenus.tokenizer import load_stage1_tokenizer  # noqa: E402


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load dialogues from JSONL file."""
    dialogues = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                dialogues.append(json.loads(line))
    return dialogues


def prepare_parquet(
    input_path: str,
    output_path: str,
    tokenizer_path: str,
    emotion: bool = False
):
    """
    Prepare TOD data in Parquet format.

    Args:
        input_path: Path to JSONL file with speech tokens
        output_path: Path to output Parquet file
        tokenizer_path: Path to tokenizer
        emotion: Whether to include emotion labels
    """
    logging.info(f"Loading dialogues from {input_path}")
    dialogues = load_jsonl(input_path)
    logging.info(f"Loaded {len(dialogues)} dialogues")

    logging.info(f"Loading the Stage 1 tokenizer from {tokenizer_path}")
    tokenizer = load_stage1_tokenizer(str(tokenizer_path), skip_special_tokens=False)

    samples = []
    for dialogue in tqdm(dialogues, desc="Processing dialogues"):
        speaker = dialogue.get('speaker', {})
        profile = format_user_profile(speaker)

        for sample in tod_json_to_samples(dialogue, profile, emotion=emotion):
            # Copy speech_token from original dialogue turns
            dialogue_turns = dialogue.get('turns', [])
            sample_turns = sample.get('turns', [])

            for orig_turn, sample_turn in zip(dialogue_turns, sample_turns):
                if 'speech_token' in orig_turn:
                    sample_turn['speech_token'] = orig_turn['speech_token']
                if 'bargein' in orig_turn:
                    sample_turn['bargein'] = orig_turn['bargein']

            samples.append(sample)

    logging.info(f"Generated {len(samples)} samples")

    logging.info("Tokenizing text...")
    tokenized_samples = list(tod_tokenize(samples, tokenizer, 'all'))
    logging.info(f"Tokenized {len(tokenized_samples)} samples")

    logging.info(f"Writing to {output_path}")

    rows = []
    for sample in tokenized_samples:
        # Extract speaker embedding if available
        speaker = sample.get('speaker') or {}
        spk_embedding = speaker.get('embedding', None)

        row = {
            'utt': sample['dialogue_id'],
            'dialogue_id': sample['dialogue_id'],
            'prompt_token': sample['prompt_token'],
            'turns': json.dumps(sample['turns']),  # Serialize turns as JSON
            'spk_embedding': spk_embedding if spk_embedding else [],
        }
        rows.append(row)

    schema = pa.schema([
        ('utt', pa.string()),
        ('dialogue_id', pa.string()),
        ('prompt_token', pa.list_(pa.int32())),
        ('turns', pa.string()),  # JSON string
        ('spk_embedding', pa.list_(pa.float32())),
    ])

    table = pa.Table.from_pylist(rows, schema=schema)

    pq.write_table(table, output_path)
    logging.info(f"Successfully wrote {len(rows)} samples to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare TOD training data in Parquet format"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL file with speech tokens"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output Parquet file"
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        required=True,
        help="Stage 1 tokenizer folder"
    )
    parser.add_argument(
        "--emotion",
        action="store_true",
        help="Include emotion labels"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    prepare_parquet(
        args.input,
        args.output,
        args.tokenizer_path,
        args.emotion
    )


if __name__ == "__main__":
    main()
