from __future__ import annotations

from dataclasses import dataclass, field, asdict, is_dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import json
import yaml

__all__ = [
    "BaseConfig",
    "LLMConfig",
    "GenerationConfig",
    "PromptConfig",
    "DatasetConfig",
    "FinetuningConfig",
    "ExperimentConfig",
]


@dataclass(slots=True)
class FinetuningConfig:
    """Configuration for the finetuning process.

    Parameters
    ----------
    num_train_epochs:
        Number of training epochs.
    per_device_train_batch_size:
        Batch size per device for training.
    per_device_eval_batch_size:
        Batch size per device for evaluation.
    learning_rate:
        Learning rate for the optimizer.
    warmup_step_ratio:
        Ratio of warmup steps to total training steps.
    logging_steps:
        Frequency of logging training metrics (in steps).
    eval_steps:
        Frequency of evaluation during training (in steps).
    evaluation_strategy:
        Evaluation strategy to use (e.g., "steps", "epoch").
    save_step_ration:
        Ratio of steps between model checkpoints.
    save_total_limit:
        Maximum number of checkpoints to keep.  Older checkpoints are
        deleted.  Defaults to 3.
    """
    save_name: str = '',
    finetuning_method: str = 'standard',  # 'standard' or 'teacher_forced'
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 8,
    per_device_eval_batch_size: int = 8,
    target_modules: Optional[List[str]] = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    learning_rate: float = 5e-5,
    weight_decay: float = 0.0,
    warmup_step_ratio: float = 0.1,
    logging_steps_ratio: float = 0.1,
    eval_steps_ratio: float = 0.1,
    save_step_ratio: float = 0.1,
    save_total_limit: int = 3,
    gradient_accumulation_steps: int = 4,
    lr_scheduler_type: str = 'cosine',  # 'linear', 'cosine', 'cosine_with_restarts', 'polynomial', 'constant', 'constant_with_warmup'
    gradient_clip_norm: float = 1.0,    
    early_stopping_threshold: float = None,
    early_stopping_patience: int = None,
    load_best_model_at_end: bool = True,
    metric_for_best_model: str = 'eval_loss',
    greater_is_better: bool = False,  
    
    lora_config: Optional[Dict[str, Any]] = None
    lora_path: Optional[str] = None

    @classmethod
    def resolve_nested(
        cls,
        save_name: str = '',
        finetuning_method: str = 'standard',  # 'standard' or 'teacher_forced'
        num_train_epochs: int = 3,
        per_device_train_batch_size: int = 8,
        per_device_eval_batch_size: int = 8,
        target_modules: Optional[List[str]] = None,
        learning_rate: float = 5e-5,
        weight_decay: float = 0.0,
        warmup_step_ratio: float = 0.1,
        logging_steps_ratio: float = 0.1,
        eval_steps_ratio: float = 0.1,
        save_step_ratio: float = 0.1,
        save_total_limit: int = 3,
        lora_config_list: Optional[Sequence[Dict[str, Any]]] = None,
        lora_path: Optional[str] = None,
        gradient_accumulation_steps: int = 4,
        lr_scheduler_type: str = 'cosine',
        gradient_clip_norm: float = 1.0,
        early_stopping_threshold: float = None,
        early_stopping_patience: int = None,
        load_best_model_at_end: bool = True,
        metric_for_best_model: str = 'eval_loss',
        greater_is_better: bool = False
    ) -> List[FinetuningConfig]:
        """Resolve nested configurations for finetuning."""
        
        def _to_list(value: Union[str, Sequence[Any], None]) -> List[Any]:
            if value is None:
                return [None]
            if isinstance(value, str):
                return [value]
            return list(value)

        lora_config_list = _to_list(lora_config_list)
        
        if isinstance(lora_config_list, dict):
            lora_config_list: List[Dict[str, Any]] = [lora_config_list]
        else:
            lora_config_list = list(lora_config_list)

        assert isinstance(lora_config_list[0], dict) or lora_config_list[0] is None, "lora_config_list must be a list of dicts or None"

        configs: List[DatasetConfig] = []
        for lora_config in lora_config_list:
            configs.append(
                cls(
                    save_name=save_name,
                    finetuning_method=finetuning_method,
                    num_train_epochs=num_train_epochs,
                    per_device_train_batch_size=per_device_train_batch_size,
                    per_device_eval_batch_size=per_device_eval_batch_size,
                    target_modules=target_modules,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    warmup_step_ratio=warmup_step_ratio,
                    logging_steps_ratio=logging_steps_ratio,
                    eval_steps_ratio=eval_steps_ratio,
                    save_step_ratio=save_step_ratio,
                    save_total_limit=save_total_limit,
                    lora_config=lora_config,
                    lora_path=lora_path,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    lr_scheduler_type=lr_scheduler_type,
                    gradient_clip_norm=gradient_clip_norm,
                    early_stopping_patience=early_stopping_patience,
                    early_stopping_threshold=early_stopping_threshold,
                    load_best_model_at_end=load_best_model_at_end,
                    metric_for_best_model=metric_for_best_model,
                    greater_is_better=greater_is_better
                )
            )
        return configs


@dataclass(slots=True)
class BaseConfig:
    """Common base class carrying attributes shared across many configurations.

    Parameters
    ----------
    start_time:
        Human readable timestamp when the configuration was instantiated.
        Defaults to the current time in `YYYY‑MM‑DD HH:MM:SS format.
    output_dir:
        Optional directory path where outputs should be written.
    experiment_type:
        Identifier describing the type of experiment (e.g., `"finetuning").
        When None the caller must set it explicitly.
    splits:
        Optional list of dataset split names applicable at the top level of
        an experiment (e.g., `["train", "validation"]).
    """

    start_time: str = field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    output_dir: Optional[str] = None
    experiment_type: Optional[str] = None
    splits: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Recursively convert the dataclass and any nested dataclasses into a dict.

        Only fields with non‑`None values are included to prevent noise in
        serialized output.  Nested dataclasses and lists of dataclasses are
        processed recursively.
        """

        def _convert(obj: Any) -> Any:
            if obj is None:
                return None
            if is_dataclass(obj):
                return {k: _convert(v) for k, v in asdict(obj).items() if v is not None}
            if isinstance(obj, list):
                return [_convert(item) for item in obj]
            return obj

        return _convert(self)

    @classmethod
    def resolve_nested(cls, **kwargs: Any) -> List[BaseConfig]:
        """Create a single configuration instance from the given parameters.

        Derived classes override this method to generate multiple
        configurations when parameters are provided as sequences.  In the
        base class the method simply returns a one‑element list containing
        `cls(**kwargs).

        Parameters
        ----------
        **kwargs:
            Arbitrary keyword arguments used to initialize the configuration.

        Returns
        -------
        List[BaseConfig]
            A list containing one initialized instance.
        """

        return [cls(**kwargs)]


@dataclass(slots=True)
class LLMConfig:
    """Configuration describing a language model.

    Parameters
    ----------
    model_name:
        Name of the model family (e.g. `"Llama-2" or "GPT-3").
    use_base_model:
        Flag indicating whether to use the base model instead of an
        instruction‑tuned variant.
    model_size:
        Variant size (e.g. `"7b", "13b", "70b").  Not all models
        support all sizes.
    """

    model_name: Optional[str] = None
    use_base_model: Optional[bool] = None
    model_size: Optional[str] = None
    model_path: Optional[str] = None


@dataclass(slots=True)
class GenerationConfig:
    """Configuration controlling text generation.

    Parameters
    ----------
    decoding_mode:
        Decoding strategy for generation (e.g. `"teacher_forced",
        `"open_generate", "logit_generate").
    polarity:
        Polarity of the generated output.  If a sequence is provided the
        :meth:resolve_nested class method will produce a separate
        :class:GenerationConfig for each element.
    is_positive:
        Derived flag indicating whether the polarity is positive or not.
    """

    decoding_mode: Optional[str] = None
    polarity: Optional[str] = None
    is_positive: Optional[bool] = None
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    do_sample: Optional[bool] = False,
    max_new_tokens: Optional[int] = 300,

    @classmethod
    def resolve_nested(
        cls,
        decoding_mode: Optional[str] = None,
        polarity: Optional[Union[str, Sequence[str]]] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        do_sample: Optional[bool] = False,
        max_new_tokens: Optional[int] = 300,
    ) -> List[GenerationConfig]:
        """Expand generation configurations for multiple polarities.

        Parameters
        ----------
        decoding_mode:
            Generation mode to apply to all returned configurations.  If
            `None a default of "open_generate" is assumed.
        polarity:
            A single string or sequence of strings indicating the
            polarities to generate.  If `None a default polarity of
            `"positive" is used.

        Returns
        -------
        List[GenerationConfig]
            A list of generation configurations, one per polarity value.
        """

        mode = decoding_mode or "open_generate"
        pol_list: Sequence[str]
        if polarity is None:
            pol_list = ["positive"]
        elif isinstance(polarity, str):
            pol_list = [polarity]
        else:
            pol_list = list(polarity)

        configs: List[GenerationConfig] = []
        for p in pol_list:
            is_pos = None
            # Derive boolean if explicit polarity strings are recognized.
            if isinstance(p, str):
                lowered = p.lower()
                if lowered in {"pos", "positive"}:
                    is_pos = True
                elif lowered in {"neg", "negative"}:
                    is_pos = False
            configs.append(
                cls(
                    decoding_mode=mode, 
                    polarity=p, 
                    is_positive=is_pos,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=do_sample,
                    max_new_tokens=max_new_tokens
                )
            )
        return configs


@dataclass(slots=True)
class PromptConfig:
    """Configuration controlling the construction of multiple choice prompts.

    The four core fields correspond to specific parts of the prompt:

    * `mcq_inst_version – identifies which instruction template to use.
    * `answer_format_version – selects the answer formatting style.
    * `option_symbol – determines how answer options are labelled.
    * `option_wrapper – defines the wrapper used around option symbols.

    To maintain backward compatibility with earlier versions of the code
    where plural field names were used (`mcq_inst_versions etc.),
    read‑only properties are provided.
    """

    mcq_inst_version: Optional[str]
    answer_format_version: Optional[str]
    option_symbol: Optional[str]
    option_wrapper: Optional[str]

    # The original implementation of :class:PromptConfig used plural field
    # names (e.g. `mcq_inst_versions) which mismatched the singular
    # semantics of each configuration instance.  To avoid breaking existing
    # imports or attribute references we provide read‑only properties that
    # proxy to the canonical singular names.  These properties should not
    # be used going forward – use the singular names instead.

    @property
    def mcq_inst_versions(self) -> str:
        return self.mcq_inst_version

    @property
    def answer_format_versions(self) -> str:
        return self.answer_format_version

    @property
    def option_symbols(self) -> str:
        return self.option_symbol

    @property
    def option_wrappers(self) -> str:
        return self.option_wrapper


    @classmethod
    def resolve_nested(
        cls,
        mcq_inst_versions: Union[str, Sequence[str]],
        answer_format_versions: Union[str, Sequence[str]],
        option_symbols: Union[str, Sequence[str]],
        option_wrappers: Union[str, Sequence[str]],
    ) -> List[PromptConfig]:
        """Enumerate the Cartesian product of prompt configuration parameters.

        Accepts either single values or sequences of values for each field
        and produces a list containing one :class:PromptConfig instance per
        combination.  This helper is commonly used to expand YAML list
        values into individual configurations.

        Parameters
        ----------
        mcq_inst_versions:
            Single instruction version or a sequence of versions.
        answer_format_versions:
            Single answer format or a sequence of formats.
        option_symbols:
            Single option symbol or a sequence of symbols.
        option_wrappers:
            Single wrapper type or a sequence of wrappers.

        Returns
        -------
        List[PromptConfig]
            A list of prompt configurations covering all combinations.
        """

        def _to_list(value: Union[str, Sequence[str], None]) -> List[Optional[str]]:
            """Normalize a potentially None, string or sequence into a list.

            A `None value produces [None] to mirror the behaviour of
            earlier versions of the code which allowed missing prompt
            parameters.
            """
            if value is None:
                return [None]
            if isinstance(value, str):
                return [value]
            return list(value)

        inst_list = _to_list(mcq_inst_versions)
        ans_list = _to_list(answer_format_versions)
        symbol_list = _to_list(option_symbols)
        wrapper_list = _to_list(option_wrappers)

        configs: List[PromptConfig] = []
        for inst, ans, sym, wrap in product(inst_list, ans_list, symbol_list, wrapper_list):
            configs.append(
                cls(
                    mcq_inst_version=inst,
                    answer_format_version=ans,
                    option_symbol=sym,
                    option_wrapper=wrap,
                )
            )
        return configs


@dataclass(slots=True)
class DatasetConfig:
    """Configuration describing a dataset split used in an experiment.

    Parameters
    ----------
    dataset:
        Name of the dataset to use.
    split:
        Name of the subset or split (e.g. `"train" or "test").  May be
        `None to indicate that no split information is required.
    num_option:
        Number of answer options to include in multiple choice questions.
    random_seed:
        Random seed used to sample or shuffle the data.
    type:
        Human readable type of dataset (e.g. `"mcqa" for multiple choice
        question answering).  Kept as a string rather than an enum to ease
        extension.
    num_permutations:
        Number of permutations to generate when sampling.
    prompt_config:
        Prompt configuration associated with this dataset.  See
        :class:PromptConfig for details.
    """

    dataset: str
    split: Optional[str]
    num_option: Optional[int]
    random_seed: Optional[int]
    type: Optional[str]
    num_permutations: Optional[int]
    prompt_config: PromptConfig

    reasoning_key: str = "reasoning"

    def make_prompt_config_id(self) -> str:
        """Compute a compact identifier summarizing the prompt configuration.

        The identifier concatenates abbreviated versions of each prompt
        parameter.  This is primarily used for naming output directories or
        filenames.  The mapping rules mirror the original code but are
        encapsulated here for clarity.  If an unknown option symbol or
        wrapper is encountered the raw value will be used.

        Returns
        -------
        str
            A compact string identifier composed of the prompt elements.
        """

        inst_id = self.prompt_config.mcq_inst_version.replace("instruction_", "inst")
        ans_id = self.prompt_config.answer_format_version.replace(
            "answer_format_", "ans"
        )
        # Map known option symbols to shorter names
        symbol_map = {
            "common_alphabet": "alpha",
            "common_alphabet_upper": "alpha-upper",
            "roman_numerals": "roman",
            "roman_numerals_upper": "roman-upper",
            "ordinal_numbers": "ordinal",
            "ordinal_numbers_upper": "ordinal-upper",
            "common_numbers": "num",
        }
        sym_id = symbol_map.get(self.prompt_config.option_symbol, self.prompt_config.option_symbol)
        # Use only the prefix before the first underscore for the wrapper
        wrap_id = self.prompt_config.option_wrapper.split("_")[0]
        return f"{inst_id}_{ans_id}_{sym_id}_{wrap_id}"

    @classmethod
    def resolve_nested(
        cls,
        datasets: Union[str, Sequence[str]],
        splits: Optional[Union[str, Sequence[Optional[str]]]],
        num_option: Optional[int],
        random_seed: Optional[int],
        type: Optional[str],
        num_permutations: Optional[int],
        prompt_configs: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
        reasoning_key: str = "reasoning",
    ) -> List[DatasetConfig]:
        """Expand dataset configurations for multiple datasets, splits and prompt sets.

        Parameters
        ----------
        datasets:
            Single dataset name or a sequence of dataset names.
        splits:
            Single split name or a sequence of split names.  `None values
            indicate that the dataset has no explicit split.
        num_option:
            Number of options for multiple choice questions.  May be `None.
        random_seed:
            Random seed for sampling operations.  May be `None.
        type:
            Type of dataset (e.g., `"mcqa").  May be None.
        num_permutations:
            Number of sampling permutations.  May be `None.
        prompt_configs:
            Either a single prompt configuration dictionary or a sequence
            thereof.  Each dictionary must contain keys
            `"mcq_inst_versions", "answer_format_versions", "option_symbols" and
            `"option_wrappers" mapping to strings or sequences of strings.
        reasoning_key:
            Key to use for reasoning data. Defaults to "reasoning".

        Returns
        -------
        List[DatasetConfig]
            A list containing one dataset configuration for every
            combination of dataset, split and prompt parameters.
        """

        def _to_list(value: Union[str, Sequence[Any], None]) -> List[Any]:
            if value is None:
                return [None]
            if isinstance(value, str):
                return [value]
            return list(value)

        ds_list = _to_list(datasets)
        split_list = _to_list(splits)

        if isinstance(prompt_configs, dict):
            prompt_config_dicts: List[Dict[str, Any]] = [prompt_configs]
        else:
            prompt_config_dicts = list(prompt_configs)

        prompt_instances: List[PromptConfig] = []
        for pc_dict in prompt_config_dicts:
            inst_versions = pc_dict.get("mcq_inst_versions")
            ans_versions = pc_dict.get("answer_format_versions")
            option_symbols = pc_dict.get("option_symbols")
            option_wrappers = pc_dict.get("option_wrappers")
            prompt_instances.extend(
                PromptConfig.resolve_nested(
                    mcq_inst_versions=inst_versions,
                    answer_format_versions=ans_versions,
                    option_symbols=option_symbols,
                    option_wrappers=option_wrappers,
                )
            )

        configs: List[DatasetConfig] = []
        for ds, split, prompt in product(ds_list, split_list, prompt_instances):
            configs.append(
                cls(
                    dataset=ds,
                    split=split,
                    num_option=num_option,
                    random_seed=random_seed,
                    type=type,
                    num_permutations=num_permutations,
                    prompt_config=prompt,
                    reasoning_key=reasoning_key,
                )
            )
        return configs


@dataclass
class ExperimentConfig(BaseConfig):
    """The configuration of one Stage 1 fine-tuning experiment."""

    llm_config: Optional[LLMConfig] = None
    generation_config_list: Optional[List[GenerationConfig]] = None
    dataset_config_list: Optional[List[DatasetConfig]] = None
    finetuning_config_list: List[FinetuningConfig] = field(default_factory=list)


    @property
    def finetuning_config(self) -> Optional[FinetuningConfig]:
        """Return the first finetuning configuration if available."""
        return self.finetuning_config_list[0] if self.finetuning_config_list else FinetuningConfig()
        

    def to_dict(self) -> Dict[str, Any]:
        """Convert the experiment configuration into a dictionary.

        This overrides :meth:BaseConfig.to_dict to include all fields
        defined on :class:ExperimentConfig as well as those inherited
        from :class:BaseConfig.
        """
        return super().to_dict()


    @classmethod
    def from_sources(
        cls,
        cli_dict: Dict[str, Any],
        cfg_path: Optional[Union[str, Path]] = None,
    ) -> List[ExperimentConfig]:
        """Combine command‑line and file configurations to produce experiments.

        Parameters
        ----------
        cli_dict:
            Dictionary of configuration values provided via the CLI.  Keys
            with a value of `None are ignored.  The key "config" is
            reserved and ignored.
        cfg_path:
            Optional path to a YAML or JSON configuration file.  If
            provided its contents will override values in `cli_dict.

        Returns
        -------
        ExperimentConfig
            A list of fully expanded experiment configurations.
        """

        merged: Dict[str, Any] = {}

        # Load from file if present.  Unknown file types raise an error.
        if cfg_path:
            path = Path(cfg_path)
            if not path.exists():
                raise FileNotFoundError(f"Configuration file not found: {path}")
            with path.open("r", encoding="utf-8") as f:
                if path.suffix.lower() in {".yaml", ".yml"}:
                    file_cfg = yaml.safe_load(f) or {}
                elif path.suffix.lower() == ".json":
                    file_cfg = json.load(f) or {}
                else:
                    raise ValueError(f"Unsupported configuration file type: {path.suffix}")
            merged.update(file_cfg)

        # CLI arguments override file configuration except for None values
        for k, v in cli_dict.items():
            if k == "config" or v is None:
                continue
            merged[k] = v

        experiment_type = merged.pop("experiment_type", None)
        output_dir = merged.pop("output_dir", None)

        config_dict = cls.build_config(merged)

        exp_config_instance = cls(
            experiment_type=experiment_type,
            output_dir=output_dir,
        )

        for key in config_dict:
            setattr(exp_config_instance, key, config_dict[key])

        return exp_config_instance

    @classmethod
    def build_config(cls, raw_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Expand nested experiment configuration sections into combinations.

        This method interprets the provided dictionary as containing
        configuration subsections (e.g., `llm_config, generation_config,
        `dataset_configs) and enumerates all combinations of those
        subsections.  Any additional keys encountered in the dictionary are
        assumed to refer to nested experiment configurations and will be
        processed recursively via :meth:from_sources.

        Parameters
        ----------
        raw_cfg:
            A dictionary representing the merged configuration after
            combining CLI and file inputs.  The dictionary may contain a
            nested section under the key `"exp_config" – if present
            configurations will be read from this subdictionary instead of
            the top level.

        Returns
        -------
        List[Dict[str, Any]]
            A list of dictionaries where each dictionary contains a unique
            combination of configuration objects.  The keys correspond to
            the names of the configuration sections (e.g., `"llm_config").
        """


        cfg = dict(raw_cfg)

        llm_data = cfg.pop("llm_config", {})
        llm_config = LLMConfig(**llm_data) if llm_data else None

        gen_data = cfg.pop("generation_config", {})
        gen_configs: List[GenerationConfig]
        if gen_data:
            gen_configs = GenerationConfig.resolve_nested(
                decoding_mode=gen_data.get("decoding_mode"),
                polarity=gen_data.get("polarity"),
                temperature=gen_data.get("temperature"),
                top_p=gen_data.get("top_p"),
                do_sample=gen_data.get("do_sample"),
                max_new_tokens=gen_data.get("max_new_tokens"),
            )
        else:
            gen_configs = [None]  # type: ignore[list-item]

        ds_dicts: Sequence[Dict[str, Any]] = cfg.pop("dataset_configs", []) or []
        dataset_configs: List[Optional[DatasetConfig]] = []
        if ds_dicts:
            for ds_dict in ds_dicts:
                dataset_configs.extend(
                    DatasetConfig.resolve_nested(
                        datasets=ds_dict.get("datasets"),
                        splits=ds_dict.get("splits"),
                        num_option=ds_dict.get("num_option"),
                        random_seed=ds_dict.get("random_seed"),
                        type=ds_dict.get("type"),
                        num_permutations=ds_dict.get("num_permutations"),
                        prompt_configs=ds_dict.get("prompt_configs", {}),
                        reasoning_key=ds_dict.get("reasoning_key", "reasoning"),
                    )
                )
        else:
            dataset_configs = [None]

        ft_dicts: Sequence[Dict[str, Any]] = cfg.pop("finetuning_configs", []) or []
        finetuning_configs: List[Optional[FinetuningConfig]] = []
        if ft_dicts:
            for ft_dict in ft_dicts:
                finetuning_configs.extend(
                    FinetuningConfig.resolve_nested(
                        save_name=ft_dict.get("save_name"),
                        finetuning_method=ft_dict.get("finetuning_method"),
                        num_train_epochs=ft_dict.get("num_train_epochs"),
                        per_device_train_batch_size=ft_dict.get("per_device_train_batch_size"),
                        per_device_eval_batch_size=ft_dict.get("per_device_eval_batch_size"),
                        target_modules=ft_dict.get("target_modules", []),
                        learning_rate=ft_dict.get("learning_rate"),
                        weight_decay=ft_dict.get("weight_decay"),
                        warmup_step_ratio=ft_dict.get("warmup_step_ratio"),
                        logging_steps_ratio=ft_dict.get("logging_steps_ratio"),
                        eval_steps_ratio=ft_dict.get("eval_steps_ratio"),
                        save_step_ratio=ft_dict.get("save_step_ratio"),
                        save_total_limit=ft_dict.get("save_total_limit"),
                        lora_config_list=ft_dict.get("lora_configs", {}),
                        gradient_accumulation_steps=ft_dict.get("gradient_accumulation_steps", 4),
                        lr_scheduler_type=ft_dict.get("lr_scheduler_type", "cosine"),
                        gradient_clip_norm=ft_dict.get("gradient_clip_norm", 1.0),
                        early_stopping_patience=ft_dict.get("early_stopping_patience"),
                        early_stopping_threshold=ft_dict.get("early_stopping_threshold"),
                        load_best_model_at_end=ft_dict.get("load_best_model_at_end", True),
                        metric_for_best_model=ft_dict.get("metric_for_best_model", "eval_loss"),
                        greater_is_better=ft_dict.get("greater_is_better", False),
                        lora_path=ft_dict.get("lora_path"),
                    )
                )
        else:
            finetuning_configs = [None]


        exp_config: List[Dict[str, Any]] = {
            "llm_config": llm_config,
            "generation_config_list": gen_configs,
            "dataset_config_list": dataset_configs,
            "finetuning_config_list": finetuning_configs
        }

        # Handle nested experiment configurations recursively
        nested_keys = list(cfg.keys())
        for key in nested_keys:
            sub_dict = cfg.pop(key)
            # Each sub_dict should be interpreted as a separate config
            exp_config[key] = cls.from_sources(sub_dict)

        return exp_config

