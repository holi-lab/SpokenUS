from __future__ import annotations

import json
import sys
import os
from typing import List, Dict

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

# The repository root, for `spokenus`; this folder's modules import each other by bare name.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from path_manager import PathManager
from exp_config import DatasetConfig
from spokenus.prompts import build_context

CONTEXT_ROLES = ("system", "user_goal", "user_profile")
TURN_ROLES = ("user", "assistant")
IGNORE_LABEL = -100


def encode_dialogue(
    messages: List[Dict],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    mask_system: bool = True,
    mask_user_turns: bool = False,
):
    """Token ids and loss labels of one dialogue.

    The dialogue starts with the same context Stage 2 and inference use
    (system prompt, goal, profile; see spokenus.prompts.build_context), followed
    by the turns as `<|im_start|>role\ncontent<|im_end|>\n`.

    The tokenizer's chat template is not used: Qwen's template renders only the
    roles it knows and silently leaves out any other, which is how the goal and
    the profile used to go missing from Stage 1 training.
    """
    by_role = {}
    turns = []
    for message in messages:
        role = message["role"]
        if role in CONTEXT_ROLES:
            if turns:
                raise ValueError(f"A {role!r} message comes after the first turn")
            by_role[role] = message["content"]
        elif role in TURN_ROLES:
            turns.append(message)
        else:
            raise ValueError(
                f"Unknown role {role!r}; expected one of {CONTEXT_ROLES + TURN_ROLES}")
    for role in ("user_goal", "user_profile"):
        if role not in by_role:
            raise ValueError(f"The dialogue has no {role!r} message")

    def ids(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    input_ids = ids(build_context(by_role["user_goal"], by_role["user_profile"]))
    labels = [IGNORE_LABEL] * len(input_ids) if mask_system else list(input_ids)
    for turn in turns:
        turn_ids = ids(f"<|im_start|>{turn['role']}\n{turn['content']}<|im_end|>\n")
        input_ids += turn_ids
        if turn["role"] == "user" and mask_user_turns:
            labels += [IGNORE_LABEL] * len(turn_ids)
        else:
            labels += turn_ids

    return input_ids[:max_length], labels[:max_length]


class TODFinetuningDataset(Dataset):
    """
    Dataset for TOD multi-turn dialogue fine-tuning.

    Expects data in format:
    {
        "dialogue_id": "...",
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user_goal", "content": "..."},
            {"role": "user_profile", "content": "..."},
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."},
            ...
        ]
    }
    """

    def __init__(
        self,
        dataset_config_list: List[DatasetConfig],
        path_manager: PathManager,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 8192,
        split: str = "train",
        mask_user_turns: bool = False,  # If True, only train on user turns
        mask_system: bool = True,  # If True, mask system prompt from loss
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.path_manager = path_manager
        self.split = split
        self.mask_user_turns = mask_user_turns
        self.mask_system = mask_system

        self.dataset_config_list = [cfg for cfg in dataset_config_list if cfg.split == split]

        self.data = []
        self.collect_data()

    def collect_data(self):
        """Collect datasets from all configurations using JSONL streaming."""
        for dataset_config in self.dataset_config_list:
            self.path_manager.setup_configs(dataset_config=dataset_config)
            data_path = self.path_manager._dataset_file()

            if not data_path.exists():
                raise FileNotFoundError(f"Data file not found: {data_path}")

            # Stream JSONL file line-by-line for memory efficiency
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        dialogue = json.loads(line)
                        self.data.append(dialogue)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        messages = item['messages']

        full_ids, label_ids = encode_dialogue(
            messages,
            self.tokenizer,
            max_length=self.max_length,
            mask_system=self.mask_system,
            mask_user_turns=self.mask_user_turns,
        )
        input_ids = torch.tensor(full_ids, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        labels = torch.tensor(label_ids, dtype=torch.long)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'dialogue_id': item.get('dialogue_id', 'unknown')
        }


def collate_fn_tod(batch, tokenizer: PreTrainedTokenizerBase = None):
    """
    Custom collate function for TOD dataset.

    Handles variable length sequences by padding to max length in batch.
    """
    pad_token_id = tokenizer.pad_token_id if tokenizer else 0

    max_length = max(item['input_ids'].size(0) for item in batch)

    batch_input_ids = []
    batch_attention_mask = []
    batch_labels = []

    for item in batch:
        input_ids = item['input_ids']
        attention_mask = item['attention_mask']
        labels = item['labels']

        pad_length = max_length - input_ids.size(0)
        if pad_length > 0:
            input_ids = torch.cat([
                input_ids,
                torch.full((pad_length,), pad_token_id, dtype=torch.long)
            ])
            attention_mask = torch.cat([
                attention_mask,
                torch.zeros(pad_length, dtype=torch.long)
            ])
            labels = torch.cat([
                labels,
                torch.full((pad_length,), -100, dtype=torch.long)
            ])

        batch_input_ids.append(input_ids)
        batch_attention_mask.append(attention_mask)
        batch_labels.append(labels)

    return {
        'input_ids': torch.stack(batch_input_ids),
        'attention_mask': torch.stack(batch_attention_mask),
        'labels': torch.stack(batch_labels)
    }
