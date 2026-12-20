from __future__ import annotations

import gc
import os
import sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: E402

import argparse
import json
import logging
from functools import partial
from typing import Iterable, Literal, Optional, Tuple

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    set_seed,
    EarlyStoppingCallback
)
import wandb

from data import FinetuningDataset, collate_fn
from tod_data import TODFinetuningDataset, collate_fn_tod
from exp_config import ExperimentConfig, FinetuningConfig
from path_manager import PathManager
from add_special_tokens import add_special_tokens_to_tokenizer

WANDB_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("finetuning_runner")

try:
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    LOGGER.warning("PEFT not available. LoRA functionality will be disabled.")

HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
DEBUG = os.getenv("DEBUG", "0") == "1"

Split = Literal["train", "validation", "test"]


def compute_metrics(eval_pred):
    """Optimized compute metrics - minimize CPU overhead"""
    predictions, labels = eval_pred
    
    if len(predictions.shape) == 3:
        predictions = predictions.argmax(-1)

    predictions, labels = predictions[:, :-1], labels[:, 1:]
    mask = labels != -100
    accuracy = (predictions[mask] == labels[mask]).mean() if mask.sum() > 0 else 0.0
    
    return {"accuracy": float(accuracy)}

class FinetuningExperimentRunner:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.finetuning_config_list: FinetuningConfig = cfg.finetuning_config_list
        self.path_manager = PathManager(cfg)
        
        set_seed(42)

        self._setup_tokenizer()
                
    def _clean_memory(self):
        """Free cached GPU memory."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        
    def _setup_wandb(self, finetuning_config: FinetuningConfig):
        """Setup WandB logging (only on rank 0 for DDP)."""
        if not WANDB_AVAILABLE:
            LOGGER.warning("WandB not available. Skipping WandB setup.")
            return

        # Only initialize wandb on rank 0 process in DDP
        import torch.distributed as dist
        if dist.is_initialized() and dist.get_rank() != 0:
            LOGGER.info(f"Skipping WandB initialization on rank {dist.get_rank()}")
            return

        project_name = "todsimulator"

        run_name = f"{finetuning_config.finetuning_method}"
        if hasattr(finetuning_config, 'lora_config') and finetuning_config.lora_config:
            run_name += f"-lora-r{finetuning_config.lora_config.get('r', 16)}"
        run_name += f"-lr{finetuning_config.learning_rate}"
        run_name += f"-bs{finetuning_config.per_device_train_batch_size}"

        wandb_key = os.environ.get('WANDB_KEY')
        if wandb_key:
            wandb.login(key=wandb_key)
        else:
            LOGGER.warning("WANDB_KEY not found in environment variables")

        LOGGER.info(f"Initializing WandB on rank 0 with project: {project_name}, run: {run_name}")
        wandb.init(
            project=project_name,
            name=run_name,
            config={
                "model_name": self.cfg.llm_config.model_name,

                "finetuning_method": finetuning_config.finetuning_method,
                "learning_rate": finetuning_config.learning_rate,
                "num_train_epochs": finetuning_config.num_train_epochs,
                "per_device_train_batch_size": finetuning_config.per_device_train_batch_size,
                "per_device_eval_batch_size": finetuning_config.per_device_eval_batch_size,
                "weight_decay": finetuning_config.weight_decay,
                "warmup_step_ratio": finetuning_config.warmup_step_ratio,
                "gradient_accumulation_steps": finetuning_config.gradient_accumulation_steps,
                "max_length": 128000,

                **(finetuning_config.lora_config or {}),
                
                "datasets": [dc.dataset for dc in self.cfg.dataset_config_list],
            },
            tags=[
                finetuning_config.finetuning_method,
                self.cfg.llm_config.model_name,
                "pytorch",
                "transformers"
            ],
        )
        
        LOGGER.info(f"WandB initialized. Project: {project_name}, Run: {run_name}")
        
        wandb.define_metric("train/loss", step_metric="train/global_step")
        wandb.define_metric("train/learning_rate", step_metric="train/global_step") 
        wandb.define_metric("train/grad_norm", step_metric="train/global_step")
        wandb.define_metric("eval/loss", step_metric="train/global_step")
        wandb.define_metric("eval/accuracy", step_metric="train/global_step")
        wandb.define_metric("eval/perplexity", step_metric="train/global_step")

    def _setup_model(self):
        """Initialize the model and tokenizer."""
        try:
            # Direct model loading without wrapper to avoid memory duplication
            LOGGER.info(f"Loading model from: {self.cfg.llm_config.model_name}")
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.cfg.llm_config.model_name,
                token=HUGGINGFACE_TOKEN,
                torch_dtype=torch.bfloat16,
                use_cache=False,  # Disable cache for training
                trust_remote_code=True,  # Some models need this
            )

            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()

            if hasattr(self, '_num_special_tokens_added') and self._num_special_tokens_added > 0:
                LOGGER.info(f"Resizing model embeddings for {self._num_special_tokens_added} new tokens...")
                self.model.resize_token_embeddings(len(self.tokenizer))
                LOGGER.info(f"Model embeddings resized to {self.model.get_input_embeddings().weight.shape[0]}")

            total_params = sum(p.numel() for p in self.model.parameters())
            LOGGER.info(f"Model loaded successfully. Total parameters: {total_params:,}")
            LOGGER.info(f"Model device: {next(self.model.parameters()).device}")
            LOGGER.info(f"Model dtype: {next(self.model.parameters()).dtype}")

        except Exception as e:
            LOGGER.error(f"Failed to load model: {e}")
            raise
        
    def _setup_tokenizer(self):
        """Initialize the model and tokenizer."""
        try:
            LOGGER.info(f"Loading Tokenizer for: {self.cfg.llm_config.model_name}")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.cfg.llm_config.model_name,
                token=HUGGINGFACE_TOKEN,
                trust_remote_code=True,
                padding_side="left",
            )
            self._clean_memory()

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                LOGGER.info("Set pad token to eos token")

            is_tod_dataset = any(dc.type == "tod" for dc in self.cfg.dataset_config_list if dc.type)
            if is_tod_dataset:
                LOGGER.info("Adding special tokens for TOD dataset...")
                num_added = add_special_tokens_to_tokenizer(
                    self.tokenizer,
                    add_transcript=True,
                    add_audio=True,
                    add_emotion=True,
                    add_disfluency=True,
                )
                LOGGER.info(f"Added {num_added} special tokens")
                LOGGER.info(f"New vocabulary size: {len(self.tokenizer)}")

                self._num_special_tokens_added = num_added
            else:
                self._num_special_tokens_added = 0

        except Exception as e:
            LOGGER.error(f"Failed to load tokenizer: {e}")
            raise
    
    def _setup_lora(self, finetuning_config: FinetuningConfig):
        """Setup LoRA configuration and apply to model."""
        if not PEFT_AVAILABLE:
            LOGGER.error("PEFT library not available. Cannot use LoRA.")
            raise ImportError("Please install PEFT library: pip install peft")
        
        default_lora_config = {
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "lora_dropout": 0.1,
            "bias": "none",
            "task_type": TaskType.CAUSAL_LM,
            "inference_mode": False,
            "init_lora_weights": True,
        }

        # Check if we should load from existing LoRA path
        if finetuning_config.lora_path:
            LOGGER.info(f"Loading existing LoRA adapter from: {finetuning_config.lora_path}")
            self.model = PeftModel.from_pretrained(
                self.model, 
                finetuning_config.lora_path, 
                is_trainable=True
            )
            LOGGER.info("LoRA adapter loaded and set to trainable.")
        else:
            lora_config_dict = finetuning_config.lora_config
            
            if lora_config_dict:
                default_lora_config.update(lora_config_dict)
            
            lora_config = LoraConfig(**default_lora_config)
            
            LOGGER.info(f"Applying LoRA with config: {default_lora_config}")
            self.model = get_peft_model(self.model, lora_config)
        
        self.model.print_trainable_parameters()

        LOGGER.info("=== LoRA Adapter Parameters ===")
        lora_params = []
        total_params = 0
        trainable_params = 0
        
        for idx, (name, param) in enumerate(self.model.named_parameters()):
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
            if 'lora' in name.lower():
                lora_params.append(name)
                if idx < 20:  # Log only first 20 LoRA params to avoid clutter
                    LOGGER.info(f"LoRA param: {name}, shape: {param.shape}, requires_grad: {param.requires_grad}")

        if not lora_params:
            LOGGER.error("ERROR: No LoRA parameters found!")
            raise RuntimeError("LoRA setup failed - no LoRA parameters found")
        else:
            LOGGER.info(f"Found {len(lora_params)} LoRA parameters")
            LOGGER.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
            
        if WANDB_AVAILABLE and wandb.run is not None:
            wandb.log({
                "model/lora_params_count": len(lora_params),
                "model/trainable_params": trainable_params,
                "model/total_params": total_params,
                "model/trainable_params_ratio": trainable_params / total_params
            })

    def prepare_datasets(self) -> Tuple[Dataset, Optional[Dataset], Optional[Dataset]]:
        """Prepare datasets for fine-tuning."""

        is_tod_dataset = any(dc.type == "tod" for dc in self.cfg.dataset_config_list if dc.type)

        if is_tod_dataset:
            LOGGER.info("Using TOD multi-turn dialogue dataset")

            train_dataset = TODFinetuningDataset(
                dataset_config_list=self.cfg.dataset_config_list,
                path_manager=PathManager(self.cfg),
                tokenizer=self.tokenizer,
                max_length=8192,
                split="train",
                mask_user_turns=False,  # Train on all turns (both user and assistant)
                mask_system=True,  # Mask system prompt from loss
            )
            LOGGER.info(f"Train dataset size: {len(train_dataset)} samples")

            val_dataset = TODFinetuningDataset(
                dataset_config_list=self.cfg.dataset_config_list,
                path_manager=PathManager(self.cfg),
                tokenizer=self.tokenizer,
                max_length=8192,
                split="validation",
                mask_user_turns=False,
                mask_system=True,
            ) if any(dc.split == "validation" for dc in self.cfg.dataset_config_list) else None
            LOGGER.info(f"Validation dataset size: {len(val_dataset) if val_dataset else 0} samples")

            test_dataset = TODFinetuningDataset(
                dataset_config_list=self.cfg.dataset_config_list,
                path_manager=PathManager(self.cfg),
                tokenizer=self.tokenizer,
                max_length=8192,
                split="test",
                mask_user_turns=False,
                mask_system=True,
            ) if any(dc.split == "test" for dc in self.cfg.dataset_config_list) else val_dataset
            LOGGER.info(f"Test dataset size: {len(test_dataset) if test_dataset else 0} samples")

            self._is_tod_dataset = True

        else:
            LOGGER.info("Using standard QA dataset")

            train_dataset = FinetuningDataset(
                dataset_config_list=self.cfg.dataset_config_list,
                finetuning_method=self.finetuning_config_list[0].finetuning_method,
                model_name=self.cfg.llm_config.model_name,
                path_manager=PathManager(self.cfg),
                tokenizer=self.tokenizer,
                max_length=128000,
                split="train",
                teacher_forcing=True
            )
            LOGGER.info(f"Train dataset size: {len(train_dataset)} samples")

            val_dataset = FinetuningDataset(
                dataset_config_list=self.cfg.dataset_config_list,
                finetuning_method=self.finetuning_config_list[0].finetuning_method,
                model_name=self.cfg.llm_config.model_name,
                path_manager=PathManager(self.cfg),
                tokenizer=self.tokenizer,
                max_length=128000,
                split="validation"
            ) if any(dc.split == "validation" for dc in self.cfg.dataset_config_list) else None
            LOGGER.info(f"Validation dataset size: {len(val_dataset) if val_dataset else 0} samples")

            test_dataset = FinetuningDataset(
                dataset_config_list=self.cfg.dataset_config_list,
                finetuning_method=self.finetuning_config_list[0].finetuning_method,
                model_name=self.cfg.llm_config.model_name,
                path_manager=PathManager(self.cfg),
                tokenizer=self.tokenizer,
                max_length=128000,
                split="test"
            ) if any(dc.split == "test" for dc in self.cfg.dataset_config_list) else val_dataset
            LOGGER.info(f"Test dataset size: {len(test_dataset) if test_dataset else 0} samples")

            self._is_tod_dataset = False

        if WANDB_AVAILABLE and wandb.run is not None:
            wandb.log({
                "dataset/train_size": len(train_dataset),
                "dataset/val_size": len(val_dataset) if val_dataset else 0,
                "dataset/test_size": len(test_dataset) if test_dataset else 0,
            })
    
        return train_dataset, val_dataset, test_dataset
    
    def _debug_first_batch(self, train_dataset):
        """Debug first batch to check data integrity."""
        from torch.utils.data import DataLoader
        
        try:
            debug_loader = DataLoader(
                train_dataset, 
                batch_size=2, 
                collate_fn=partial(collate_fn, tokenizer=self.tokenizer)
            )
            
            first_batch = next(iter(debug_loader))
            
            LOGGER.info("=== FIRST BATCH DEBUG ===")
            LOGGER.info(f"Input IDs shape: {first_batch['input_ids'].shape}")
            LOGGER.info(f"Labels shape: {first_batch['labels'].shape}")
            LOGGER.info(f"Attention mask shape: {first_batch['attention_mask'].shape}")
            LOGGER.info(f"Labels sample (last 20): {first_batch['labels'][0][-20:]}")
            LOGGER.info(f"Input IDs sample (last 20): {first_batch['input_ids'][0][-20:]}")
            
            non_padding_labels = (first_batch['labels'] != -100).sum()
            total_labels = first_batch['labels'].numel()
            
            LOGGER.info(f"Non-padding labels: {non_padding_labels}")
            LOGGER.info(f"Total labels: {total_labels}")
            LOGGER.info(f"Label ratio: {non_padding_labels/total_labels:.2%}")
            
            self.model.eval()
            with torch.no_grad():
                device_batch = {k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v 
                              for k, v in first_batch.items()}
                outputs = self.model(**device_batch)
                
                LOGGER.info(f"Manual loss: {outputs.loss}")
                if outputs.loss is not None:
                    LOGGER.info(f"Loss is finite: {torch.isfinite(outputs.loss)}")
                    LOGGER.info(f"Loss value: {outputs.loss.item()}")
                
                predictions = outputs.logits.argmax(-1)
                sample_pred_text = self.tokenizer.decode(predictions[0][-20:], skip_special_tokens=True)
                sample_true_text = self.tokenizer.decode(first_batch['input_ids'][0][-20:], skip_special_tokens=True)

                LOGGER.info(f"Sample prediction: {sample_pred_text}")
                LOGGER.info(f"Sample true text: {sample_true_text}")
            
            LOGGER.info("=== END BATCH DEBUG ===")
            
            if WANDB_AVAILABLE and wandb.run is not None:
                wandb.log({
                    "debug/batch_size": len(first_batch['input_ids']),
                    "debug/seq_length": first_batch['input_ids'].shape[1],
                    "debug/non_padding_labels": non_padding_labels.item(),
                    "debug/total_labels": total_labels,
                    "debug/label_ratio": (non_padding_labels/total_labels).item(),
                    "debug/manual_loss": outputs.loss.item() if outputs.loss is not None else 0.0
                })
                
        except Exception as e:
            LOGGER.error(f"Error in debug_first_batch: {e}")
            # Don't fail the entire training run due to debug issues
            pass
    
    def _run_finetuning(
        self,
        finetuning_config: FinetuningConfig,
        train_dataset: FinetuningDataset,
        val_dataset: Optional[FinetuningDataset],
        test_dataset: Optional[FinetuningDataset],
    ):
        """Run fine-tuning for a specific dataset and generation configuration."""

        LOGGER.info(f"Starting fine-tuning for dataset: {finetuning_config}")

        self.path_manager.setup_configs(
            finetuning_config=finetuning_config
        )
        
        self._setup_wandb(finetuning_config)

        self._setup_model()
        
        if (hasattr(finetuning_config, 'lora_config') and finetuning_config.lora_config) or \
           (hasattr(finetuning_config, 'lora_path') and finetuning_config.lora_path):
            self._setup_lora(finetuning_config)


        output_dir = self.path_manager.get_finetuning_output("model")

        num_processes = max(1, int(os.environ.get("WORLD_SIZE", "1")))
        schedule = training_schedule(finetuning_config, len(train_dataset), num_processes)
        all_steps, effective_steps = schedule["all_steps"], schedule["effective_steps"]
        warmup_steps, eval_steps = schedule["warmup_steps"], schedule["eval_steps"]
        save_steps, logging_steps = schedule["save_steps"], schedule["logging_steps"]

        LOGGER.info("Training setup:")
        LOGGER.info(f"  Total steps: {all_steps}")
        LOGGER.info(f"  Effective steps (w/ grad accumulation): {effective_steps}")
        LOGGER.info(f"  Warmup steps: {warmup_steps} ({finetuning_config.warmup_step_ratio:.2%})")
        LOGGER.info(f"  Eval steps: {eval_steps}")
        LOGGER.info(f"  Save steps: {save_steps}")
        LOGGER.info(f"  Logging steps: {logging_steps}")

        import torch.distributed as dist
        is_main_process = not dist.is_initialized() or dist.get_rank() == 0

        # Only report to WandB from rank 0 process
        report_to_val = "wandb" if (WANDB_AVAILABLE and is_main_process) else None
        run_name_val = wandb.run.name if (WANDB_AVAILABLE and wandb.run is not None) else None

        LOGGER.info(f"  Report to: {report_to_val} (is_main_process: {is_main_process})")

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=finetuning_config.num_train_epochs,
            learning_rate=float(finetuning_config.learning_rate),
            per_device_train_batch_size=finetuning_config.per_device_train_batch_size,
            gradient_accumulation_steps=finetuning_config.gradient_accumulation_steps,
            group_by_length=False,

            ddp_find_unused_parameters=True,  # Set to False for better performance with LoRA
            ddp_backend="nccl",  # Use NCCL backend for multi-GPU training

            weight_decay=finetuning_config.weight_decay,
            lr_scheduler_type=finetuning_config.lr_scheduler_type,
            warmup_steps=warmup_steps,
            max_grad_norm=finetuning_config.gradient_clip_norm,

            per_device_eval_batch_size=finetuning_config.per_device_eval_batch_size,
            eval_strategy="steps" if val_dataset else "no",
            eval_steps=eval_steps if val_dataset else None,
            save_steps=save_steps,
            save_total_limit=finetuning_config.save_total_limit,
            load_best_model_at_end=finetuning_config.load_best_model_at_end if val_dataset else False,
            metric_for_best_model=finetuning_config.metric_for_best_model if val_dataset else None,
            greater_is_better=finetuning_config.greater_is_better if val_dataset else False,
            eval_accumulation_steps=4,

            logging_steps=logging_steps,
            report_to=report_to_val,  # Only report to WandB from rank 0
            run_name=run_name_val,

            bf16=True,
            fp16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, 

            remove_unused_columns=False,
            dataloader_pin_memory=False,
            dataloader_drop_last=False,
            
            prediction_loss_only=True,
        )
        
        if hasattr(self, '_is_tod_dataset') and self._is_tod_dataset:
            data_collator = partial(collate_fn_tod, tokenizer=self.tokenizer)
            LOGGER.info("Using TOD collate function")
        else:
            data_collator = partial(collate_fn, tokenizer=self.tokenizer)
            LOGGER.info("Using standard collate function")

        self.model.train()

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(
                early_stopping_patience=finetuning_config.early_stopping_patience,
                early_stopping_threshold=finetuning_config.early_stopping_threshold
            )] if val_dataset and (finetuning_config.early_stopping_patience) else [],
        )
        
        LOGGER.info("Starting training...")
        try:
            resume_ckpt = self.cfg.llm_config.model_path if self.cfg.llm_config.model_path else None
            train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

            LOGGER.info("Training completed successfully!")
            LOGGER.info(f"Final training loss: {train_result.training_loss:.4f}")
            LOGGER.info(f"Total training steps: {train_result.global_step}")
            LOGGER.info(f"Training metrics: {train_result.metrics}")
            
            if WANDB_AVAILABLE and wandb.run is not None:
                wandb.log({
                    "final/training_loss": train_result.training_loss,
                    "final/total_steps": train_result.global_step,
                    "final/train_runtime": train_result.metrics.get('train_runtime', 0),
                    "final/train_samples_per_second": train_result.metrics.get('train_samples_per_second', 0),
                })
                
        except Exception as e:
            LOGGER.error(f"Training failed: {e}")
            if WANDB_AVAILABLE and wandb.run is not None:
                wandb.log({"training_failed": True, "error": str(e)})
            raise
        
        try:
            trainer.save_model()
            LOGGER.info(f"Model saved successfully to {output_dir}")
        except Exception as e:
            LOGGER.error(f"Failed to save model: {e}")
            if WANDB_AVAILABLE and wandb.run is not None:
                wandb.log({"model_save_failed": True, "save_error": str(e)})
        
        LOGGER.info("Model is now ready for inference!")
        
        if val_dataset:
            try:
                LOGGER.info("Final evaluation on validation set...")
                final_eval = trainer.evaluate()
                LOGGER.info(f"Final validation results: {final_eval}")
                
                if WANDB_AVAILABLE and wandb.run is not None:
                    wandb.log({
                        "final/val_loss": final_eval.get('eval_loss', 0),
                        "final/val_accuracy": final_eval.get('eval_accuracy', 0),
                        "final/val_perplexity": final_eval.get('eval_perplexity', 0),
                    })
            except Exception as e:
                LOGGER.error(f"Final validation failed: {e}")
        
        if test_dataset:
            try:
                LOGGER.info("Evaluating on test set...")
                test_results = trainer.evaluate(eval_dataset=test_dataset)
                LOGGER.info(f"Test results: {test_results}")
                
                if WANDB_AVAILABLE and wandb.run is not None:
                    wandb.log({
                        "final/test_loss": test_results.get('eval_loss', 0),
                        "final/test_accuracy": test_results.get('eval_accuracy', 0),
                        "final/test_perplexity": test_results.get('eval_perplexity', 0),
                    })
                
                results_path = self.path_manager.get_finetuning_output("metadata")
                with open(results_path, 'w') as f:
                    json.dump(test_results, f, indent=2)
                    
            except Exception as e:
                LOGGER.error(f"Test evaluation failed: {e}")
        
        try:
            config_path = self.path_manager.get_finetuning_output("configs")
            with open(config_path, "w") as f:
                json.dump(self.cfg.to_dict(), f, indent=2, default=str)
            LOGGER.info(f"Configuration saved to {config_path}")
        except Exception as e:
            LOGGER.error(f"Failed to save configuration: {e}")
        
        if WANDB_AVAILABLE and wandb.run is not None:
            try:
                wandb.run.summary["status"] = "completed"
                wandb.run.summary["final_train_loss"] = train_result.training_loss
                if val_dataset and 'final_eval' in locals():
                    wandb.run.summary["final_val_loss"] = final_eval.get('eval_loss', 0)
                    wandb.run.summary["final_val_accuracy"] = final_eval.get('eval_accuracy', 0)
                
                wandb.finish()
                LOGGER.info("WandB run finished successfully")
            except Exception as e:
                LOGGER.warning(f"Failed to finish WandB run: {e}")
        
        LOGGER.info(f"Fine-tuning completed. Model saved to {output_dir}")
    
    def run_all(self):
        """Run fine-tuning for all dataset and generation configurations."""
        
        LOGGER.info("Preparing datasets...")
        try:
            train_dataset, val_dataset, test_dataset = self.prepare_datasets()
        except Exception as e:
            LOGGER.error(f"Failed to prepare datasets: {e}")
            raise

        for i, finetuning_config in enumerate(self.finetuning_config_list):
            LOGGER.info(f"Starting experiment {i+1}/{len(self.finetuning_config_list)}")
            self._run_finetuning(
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                test_dataset=test_dataset,
                finetuning_config=finetuning_config,
            )
            LOGGER.info(f"Experiment {i+1} completed successfully")
        
        LOGGER.info("All fine-tuning experiments completed.")

def training_batches(num_examples: int, per_device_batch_size: int, num_processes: int) -> int:
    """Batches one process handles per epoch when the data is split over `num_processes`."""
    return int(num_examples / (per_device_batch_size * num_processes))


def training_schedule(config: FinetuningConfig, num_examples: int, num_processes: int) -> dict:
    """Optimiser steps of the run, and the warmup, evaluation, saving and logging intervals in steps.

    Under DDP each process sees its own share of the data, so the number of
    optimiser steps shrinks with the number of processes.
    """
    all_steps = training_batches(num_examples, config.per_device_train_batch_size, num_processes) * config.num_train_epochs
    effective_steps = all_steps // config.gradient_accumulation_steps
    eval_steps = int(config.eval_steps_ratio * effective_steps)
    save_steps = int(config.save_step_ratio * effective_steps)
    if eval_steps > 0:
        save_steps = max(1, int(save_steps / eval_steps)) * eval_steps
    logging_steps = int(config.logging_steps_ratio * effective_steps) if config.logging_steps_ratio else 0.100 * effective_steps
    return {
        "all_steps": all_steps,
        "effective_steps": effective_steps,
        "warmup_steps": int(config.warmup_step_ratio * effective_steps),
        "eval_steps": eval_steps,
        "save_steps": save_steps,
        "logging_steps": logging_steps,
    }


def parse_cli(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for fine-tuning."""
    p = argparse.ArgumentParser(description="Fine-tune transformer models with LoRA.")
    
    p.add_argument("--config", type=str, help="Path to configuration YAML/JSON file")
    
    return p.parse_args(argv)

def main() -> None:
    try:
        args = parse_cli()
        
        cfg = ExperimentConfig.from_sources(vars(args), cfg_path=args.config)
        LOGGER.info("ExperimentConfig:\n%s", json.dumps(cfg.to_dict(), indent=2, default=str))
        
        runner = FinetuningExperimentRunner(cfg)
        runner.run_all()
        
        LOGGER.info("All experiments completed successfully!")
        
    except Exception as e:
        LOGGER.error(f"Main execution failed: {e}")
        if WANDB_AVAILABLE:
            try:
                if wandb.run is not None:
                    wandb.run.finish(exit_code=1)
            except Exception:
                pass
        raise

def clean_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

if __name__ == "__main__":
    clean_memory()
    main()