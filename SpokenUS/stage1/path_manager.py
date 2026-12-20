import os
import sys
from pathlib import Path
from typing import Literal, Optional
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exp_config import DatasetConfig, ExperimentConfig, FinetuningConfig, GenerationConfig  # noqa: E402
from spokenus.settings import require_path  # noqa: E402

DATA_DIR_ENV = "SPOKENUS_STAGE1_DATA_DIR"

BASE_DIR = Path(__file__).resolve().parent
DEBUG = os.getenv("DEBUG", "0") == "1"

class PathManager:
    def __init__(
        self, 
        cfg: ExperimentConfig,
    ) -> None:
        self.cfg = cfg
        self.llm_config = cfg.llm_config

        self.dataset_config: Optional[DatasetConfig] = None
        self.generation_config: Optional[GenerationConfig] = None
        self.finetuning_config: Optional[FinetuningConfig] = None

        self.output_dir_name = "outputs" if not DEBUG else "debug_outputs"
        self.datetime_string = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base_path = Path(cfg.output_dir) if cfg.output_dir else BASE_DIR / self.output_dir_name
        self.path = None

    def setup_configs(
        self,
        dataset_config: DatasetConfig = None,
        generation_config: GenerationConfig = None,
        finetuning_config: Optional[object] = None,
    ) -> None:
        self.dataset_config = dataset_config
        self.generation_config = generation_config
        self.finetuning_config = finetuning_config

        self.base_path.mkdir(parents=True, exist_ok=True)

    def config_sanity_check(self) -> None:
        if not self.finetuning_config:
            raise ValueError("finetuning_config is not set; call setup_configs first")

    def _make_path(self, *parts: str, mkdir: bool = True) -> Path:
        dir_path = self.base_path.joinpath(*parts)
        if mkdir:
            dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path
    
    def _get_llm_name(self) -> str:
        if not self.llm_config:
            raise ValueError("LLM configuration is not set.")
        return f"{self.llm_config.model_name.lstrip('/')}_{self.llm_config.model_size}"

    def _get_filename(self, output_type: str, prefix: str = "") -> str:
        if output_type == "metadata":
            return f"{prefix}_.json"
        if output_type == "configs":
            return f"config_{self.datetime_string}.json"
        raise ValueError(f"Unknown output type: {output_type}")

    def get_finetuning_output(self, output_type: Literal["model", "metadata", "configs"]):
        """Get output path for fine-tuning experiments."""
        self.config_sanity_check()

        hyperparams = ''
        hyperparams += f"epochs_{getattr(self.cfg.finetuning_config, 'num_train_epochs', 3)}"
        hyperparams += f"_lr_{getattr(self.cfg.finetuning_config, 'learning_rate', 5e-5)}"
        hyperparams += f"_batch_{getattr(self.cfg.finetuning_config, 'per_device_train_batch_size', 8)}"

        # Only add LoRA params if LoRA is configured
        lora_params = ''
        if hasattr(self.cfg.finetuning_config, 'lora_config') and self.cfg.finetuning_config.lora_config:
            lora_params += f"_r_{self.cfg.finetuning_config.lora_config.get('r', None)}"
            lora_params += f"_alpha_{self.cfg.finetuning_config.lora_config.get('lora_alpha', None)}"
            lora_params += f"_dropout_{self.cfg.finetuning_config.lora_config.get('lora_dropout', None)}"
        else:
            lora_params = "_full"  # Indicate full fine-tuning (not LoRA)

        dir_path = self._make_path(
            self._get_llm_name(),
            "finetuning",
            self.finetuning_config.save_name,
            hyperparams + lora_params,
        )
            
        if output_type == "model":
            self.path = dir_path / "model"
        else:
            fname = self._get_filename(output_type, prefix=output_type)
            self.path = dir_path / fname
        
        return self.path

    def _dataset_file(self) -> Path:
        """The data file of the current dataset config, inside SPOKENUS_STAGE1_DATA_DIR.

        Dialogue data: {split}_chat.jsonl, with "validation" written as "valid".
        Other datasets: {dataset}/{split}/{type}.json
        """
        data_dir = require_path(DATA_DIR_ENV)
        if self.dataset_config.type == "tod":
            split_name = "valid" if self.dataset_config.split == "validation" else self.dataset_config.split
            return data_dir / f"{split_name}_chat.jsonl"
        return data_dir / self.dataset_config.dataset / self.dataset_config.split / f"{self.dataset_config.type}.json"
