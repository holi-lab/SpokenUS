# Stage 1: text-only fine-tuning

Stage 1 fine-tunes Qwen2.5-3B on dialogue transcripts so that it writes user
turns with emotion and disfluency tags. It also adds the 16 special tokens
SpokenUS uses (`add_special_tokens.py`); `spokenus.tokenizer` checks that a
tokenizer folder has exactly these, in this order.

    # 1. dialogues (JSONL) -> chat-format training data, one file per split
    python stage1/prepare_tod_data.py --input train.jsonl \
        --output "$SPOKENUS_STAGE1_DATA_DIR/train_chat.jsonl" --include-emotions --output-jsonl
    python stage1/prepare_tod_data.py --input valid.jsonl \
        --output "$SPOKENUS_STAGE1_DATA_DIR/valid_chat.jsonl" --include-emotions --output-jsonl

    # 2. fine-tune (settings in stage1/sft.yaml)
    scripts/train_stage1.sh stage1/sft.yaml 4

`stage1/sft.yaml` holds the settings of the run behind the released Stage 1
model, which ran on 4 GPUs. Its step intervals are ratios of the run's length,
so they match that run only on 4 GPUs.

Stage 1 saves the model and tokenizer under the config's `output_dir`, in
`<model>_None/finetuning/<save_name>/<hyperparameters>_full/model`. That folder
is what `SPOKENUS_STAGE1_DIR` points at for Stage 2 and for inference.
