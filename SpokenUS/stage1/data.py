from __future__ import annotations
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: E402

import json
import yaml
from pathlib import Path
from typing import List, Dict

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from path_manager import PathManager
from exp_config import DatasetConfig

class TemplateError(RuntimeError):
    """Raised when a prompt template or option type is missing."""


def _load_yaml(path: Path) -> Dict:
    """Load a YAML file exactly once and cache the result."""
    if not hasattr(_load_yaml, "_cache"):
        _load_yaml._cache = {}  # type: ignore[attr-defined]
    if path not in _load_yaml._cache:  # type: ignore[attr-defined]
        try:
            with path.open(encoding="utf-8") as fh:
                _load_yaml._cache[path] = yaml.safe_load(fh)  # type: ignore[attr-defined]
        except FileNotFoundError as exc:
            raise TemplateError(f"Cannot find YAML file: {path}") from exc
    return _load_yaml._cache[path]  # type: ignore[attr-defined]


def _load_json(path: Path) -> Dict:
    """Load a JSON file exactly once and cache the result."""
    if not hasattr(_load_json, "_cache"):
        _load_json._cache = {}  # type: ignore[attr-defined]
    if path not in _load_json._cache:  # type: ignore[attr-defined]
        try:
            with path.open(encoding="utf-8") as fh:
                _load_json._cache[path] = json.load(fh)  # type: ignore[attr-defined]
        except FileNotFoundError as exc:
            raise TemplateError(f"Cannot find JSON file: {path}") from exc
    return _load_json._cache[path]  # type: ignore[attr-defined]

class FinetuningDataset(Dataset):
    """Dataset for fine-tuning with input-output pairs."""
    
    def __init__(
        self,
        finetuning_method: str,
        model_name: str,
        dataset_config_list: List[DatasetConfig],
        path_manager: PathManager,
        tokenizer: AutoTokenizer,
        max_length: int = 512,
        split: str = "train",
        teacher_forcing: bool = None  # None means auto-determine based on split
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        self.path_manager = path_manager
        self.split = split

        self.finetuning_method = finetuning_method
        self.model_name = model_name
        self.dataset_config_list = [cfg for cfg in dataset_config_list if cfg.split == split]

        self.data = []
        self.lengths = []
        self.collect_data()

        # Auto-determine teacher_forcing based on split if not explicitly set
        if teacher_forcing is None:
            # Use teacher forcing only for training when generation_config specifies it
            if split == "train" and self.finetuning_method == "teacher_forced":
                self.teacher_forcing = True
            else:
                # For validation/test, always use standard fine-tuning (prompt masking)
                self.teacher_forcing = False
        else:
            self.teacher_forcing = teacher_forcing

    def collect_data(self):
        """Collect datasets based on configurations."""

        for dataset_config in self.dataset_config_list:
            self.path_manager.setup_configs(
                dataset_config=dataset_config
            )

            data_path = self.path_manager._dataset_file()

            if data_path.exists():
                with open(data_path, 'r') as f:
                    data = json.load(f)
                
                for d in data:
                    ground_truth = d['ground_truth']
                    if isinstance(ground_truth, list):
                        ground_truth = ", ".join(ground_truth)

                    model_response = ground_truth + "\n\nExplanation:" + d[dataset_config.reasoning_key]

                    message = [
                        {
                            "role": "user", 
                            "content": d['user_prompt']
                        },
                        {
                            "role": "assistant", 
                            "content": model_response
                        }
                    ]

                    query_ids = self.tokenizer.apply_chat_template(
                        [message[0]], tokenize=True
                    )

                    full_ids = self.tokenizer.apply_chat_template(
                        message, tokenize=True 
                    )

                    query_length = len(query_ids) + 4  # +5 for assistant role tokens

                    self.data.append({
                        "full_ids": full_ids,
                        "query_ids": query_ids,
                        "query_length": query_length,
                    })
                    self.lengths.append(len(full_ids))

            else:
                raise FileNotFoundError(f"Data file not found: {data_path}")
            
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        input_ids = torch.tensor(item['full_ids'], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()

        if not self.teacher_forcing:
            prompt_length = item['query_length']
            labels[:prompt_length] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }

def collate_fn(batch, tokenizer: PreTrainedTokenizerBase = None):
    """Custom collate function to handle variable length sequences."""
    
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
            input_ids = torch.cat([input_ids, torch.full((pad_length,), pad_token_id, dtype=torch.long)])
            attention_mask = torch.cat([attention_mask, torch.zeros(pad_length, dtype=torch.long)])
            labels = torch.cat([labels, torch.full((pad_length,), -100, dtype=torch.long)])

        batch_input_ids.append(input_ids)
        batch_attention_mask.append(attention_mask)
        batch_labels.append(labels)
    
    return {
        'input_ids': torch.stack(batch_input_ids).to("cuda" if torch.cuda.is_available() else "cpu"),
        'attention_mask': torch.stack(batch_attention_mask).to("cuda" if torch.cuda.is_available() else "cpu"),
        'labels': torch.stack(batch_labels).to("cuda" if torch.cuda.is_available() else "cpu")
    }