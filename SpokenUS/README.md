# SpokenUS

Code for **SpokenUS: A Spoken User Simulator for Task-Oriented Dialogue**
(EMNLP 2026): training and inference.

SpokenUS plays the user in a spoken task-oriented dialogue. Given a goal, a
speaker profile and the dialogue so far as audio, it decides when to take the
turn (including barge-in), writes the transcript of its next turn with emotion
and disfluency tags, and speaks it.

## Layout

| Path | What it is |
|---|---|
| `spokenus/` | Model, tokenizer, prompts, Stage 2 data pipeline and training loop, and the inference entry point `spokenus.simulator.TODSimulator` |
| `spokenus/vendor/` | Files taken from CosyVoice and Matcha-TTS |
| `stage1/` | Stage 1: text-only fine-tuning of Qwen2.5-3B |
| `tools/` | Stage 2 data preparation |
| `configs/` | `stage2.yaml` (training) and `inference.yaml` |
| `scripts/` | Launch scripts |

## Setup

Python 3.10 to 3.12.

    pip install -e ".[train]"
    cp .env.example .env      # then fill it in

| Variable | Points at |
|---|---|
| `SPOKENUS_LLM` | The SpokenUS checkpoint |
| `SPOKENUS_MODEL_DIR` | Folder with `flow.pt` and `hift.pt` |
| `SPOKENUS_COSYVOICE3_DIR` | Fun-CosyVoice3-0.5B: `campplus.onnx`, `speech_tokenizer_v3.onnx`, `spk2info.pt` |
| `SPOKENUS_STAGE1_DIR` | The Stage 1 model and tokenizer |
| `SPOKENUS_PROMPT_WAV` | A recording of the voice the simulated user speaks with |
| `SPOKENUS_DATA_DIR` | Folder with `train.data.list` and `valid.data.list` (Stage 2 training only) |
| `SPOKENUS_STAGE1_DATA_DIR` | Folder with `train_chat.jsonl` and `valid_chat.jsonl` (Stage 1 training only) |

## Inference

```python
from spokenus.simulator import TODSimulator

simulator = TODSimulator()
history = [
    {"role": "assistant", "audio": "assistant_turn_0.wav"},
]
for output in simulator.simulate_text_then_speech(goal, profile, history, prompt_wav="voice.wav"):
    waveform = output["tts_speech"]        # (1, samples) at simulator.sample_rate
    transcript = output["text_response"]   # with emotion and disfluency tags
```

While the assistant is speaking, the simulator listens and decides when to take
the turn (Listening Mode):

```python
heard = simulator.listen(goal, profile, history, assistant_audio="assistant_turn_1.wav")
heard["decision"]   # "turn_end", "barge_in", or "listen" if nothing fires
heard["frame"]      # speech token (25 per second) at which it fires
heard["probs"]      # (T, 3) listen, turn-end and barge-in probabilities per token
```

Optionally, on a live assistant turn, `listen_stream` takes the speech tokens
from an iterable as they arrive and stops reading at the first decision:

```python
for step in simulator.listen_stream(goal, profile, history, incoming_speech_tokens):
    step["decision"]   # "listen" until the turn ends or the user barges in
```

Generation does not listen by default. With `listening=True`,
`simulate_text_then_speech` runs Listening Mode on the last assistant turn first;
on a barge-in the user starts speaking at that point, so only the part of the
assistant turn heard so far stays in context. The decision is returned as
`output["listening"]`.

## Training

**Stage 1** (text only), see `stage1/README.md`:

    scripts/train_stage1.sh stage1/sft.yaml 4

**Stage 2** (transcript, speech and turn-taking, on top of Stage 1):

    python tools/extract_speech_tokens.py --input dialogues.jsonl --output with_tokens.jsonl \
        --onnx_path "$SPOKENUS_COSYVOICE3_DIR/speech_tokenizer_v3.onnx" --resume
    python tools/prepare_tod_parquet.py --input with_tokens.jsonl --output train.parquet \
        --tokenizer_path "$SPOKENUS_STAGE1_DIR" --emotion
    python tools/shard_parquet.py --input train.parquet --output_dir shards \
        --num_shards 40 --data_list "$SPOKENUS_DATA_DIR/train.data.list"

Training also expects `"$SPOKENUS_DATA_DIR/valid.data.list"`: run the same three
tools on the validation dialogues. Its shards are only read when `do_cv` is on
in `configs/stage2.yaml`.

    scripts/train_stage2.sh

**Flow and HiFT** (speech tokens to waveform, `flow.pt` and `hift.pt`): the
training code is unchanged from [CosyVoice](https://github.com/FunAudioLLM/CosyVoice).
Follow its Fun-CosyVoice3 recipe and train on the SpokenTOD audio.

## Citation

```bibtex
@inproceedings{lee-etal-2026-spokenus,
    title = "{S}poken{US}: A Spoken User Simulator for Task-Oriented Dialogue",
    author = "Lee, Jonggeun  and
      Pyo, Junseong  and
      Park, Jeongmin  and
      Jo, Yohan",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.87/",
    doi = "10.18653/2026.emnlp-main.87",
    pages = "2035--2070",
    ISBN = "979-8-89176-459-0"
}
```

## Licence

Apache License 2.0. Third-party code is listed in `NOTICE`.
