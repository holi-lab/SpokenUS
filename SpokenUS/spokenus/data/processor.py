"""
Stage 2 data pipeline for SpokenUS.

Each function is one step of the pipeline listed in configs/stage2.yaml. The
steps before `tod_expand_turns` work on whole dialogues, the steps after it on
single turns.

Derived from the CosyVoice dataset processor (Apache License 2.0,
Copyright (c) 2024 Alibaba Inc, authors: Xiang Lyu), extended for
task-oriented dialogue.
"""

import json
import logging
import random
from typing import Dict, Generator, Any

import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence

from spokenus.prompts import build_context
from spokenus.vendor.cosyvoice.utils.common import IGNORE_ID


def format_goal(goal: Dict[str, Any]) -> str:
    """
    Extract goal text directly from data.

    Args:
        goal: Dictionary with 'text' key

    Returns:
        Goal text string
    """
    return goal.get('text', '')


def format_tod_prompt(
    goal: Dict[str, Any],
    profile: str,
) -> str:
    """
    Format TOD prompt for model input (text-only part: goal + profile).

    History is provided separately as speech tokens, not as text.

    Args:
        goal: Goal dictionary with 'text' and/or 'structured'
        profile: User profile string (e.g., "You are a 25 year old male from Korea.")

    Returns:
        Formatted prompt string (goal + profile only)
    """
    return build_context(format_goal(goal), profile)


def tod_json_to_samples(
    dialogue: Dict[str, Any],
    profile: str = "You are a user participating in a task-oriented dialogue.",
    emotion: bool = False
) -> Generator[Dict[str, Any], None, None]:
    """
    Convert a TOD dialogue JSON to a single multi-turn training sample.

    Creates one sample per dialogue with:
    - tod_prompt: Goal + profile as text
    - turns: List of all dialogue turns (user and assistant) with:
      - role: 'user' or 'assistant'
      - text: Clean text (for user: without disfluency tags)
      - text_target: Target text (for user: with disfluency tags like [REP], [DM], [EDIT])
      - audio_path: Path to audio file (will be converted to speech_token later)
      - disfluency: Disfluency metadata (for user turns only)
      - emotion_label, emotion_name: Emotion info (for user turns)
      - speech_token: Will be added during audio processing from audio_path

    Note: speech_token should be extracted from audio_path using audio tokenizer
    and stored in the parquet file during preprocessing.

    Args:
        dialogue: Complete dialogue JSON
        profile: User profile string

    Yields:
        Single training sample for the entire dialogue
    """
    dialogue_id = dialogue.get('dialogue_id', 'unknown')
    goal = dialogue.get('goal', {})
    speaker = dialogue.get('speaker', {})
    turns = dialogue.get('turns', [])

    profile = format_user_profile(speaker)

    tod_prompt = format_tod_prompt(goal, profile)

    # Process all turns (including <EOD> marker for dialogue termination learning)
    processed_turns = []
    for turn in turns:
        role = turn.get('role', 'unknown')
        
        emotion_existed = turn.get('emotion', None)
        if emotion_existed:
            emotion_label = emotion_existed
        else:
            emotion_label = {}

        turn_data = {
            'role': role,
            'text': turn.get('text', ''),
            'audio_path': turn.get('audio_path', ''),  # Path to audio file for speech token extraction
        }

        if role == 'user':
            # Note: <EOD> marker is included to learn dialogue termination
            turn_data['text_target'] = turn.get('tagged', turn_data['text'])

            if emotion and emotion_label.get("name"):
                emotion_name = emotion_label.get("name")
                emotion_tag = f"<|{emotion_name}|>"
                if not turn_data['text_target'].startswith(emotion_tag):
                    turn_data['text_target'] = f"{emotion_tag}{turn_data['text_target']}"
        else:
            turn_data['text_target'] = turn_data['text']

            if 'bargein' in turn:
                # Add barge-in metadata for later processing
                # Actual speech tokens will be added during audio preprocessing
                turn_data['bargein'] = {
                    'type': turn['bargein'].get('type', ''),
                    'subtype': turn['bargein'].get('subtype', ''),
                    'barge_in_audio_path': turn.get('barge_in_audio_path', ''),  # User's barge-in audio
                    'text_position': turn_data['text'].find('<bargein>') if '<bargein>' in turn_data['text'] else -1
                }

        processed_turns.append(turn_data)

    yield {
        'dialogue_id': dialogue_id,
        'tod_prompt': tod_prompt,
        'turns': processed_turns,
        'goal': goal,
        'profile': profile,
        'speaker': speaker,
    }


def tod_parquet_opener(data, mode='train', tts_data={}):
    """
    Open TOD parquet files and yield samples.

    Expected parquet schema:
    - dialogue_id: str
    - tod_prompt: str (goal + profile text)
    - turns: List[Dict] with each turn containing:
        - role: str ('user' or 'assistant')
        - text: str (clean text)
        - text_target: str (with disfluency tags for user)
        - text_token: List[int] (tokenized text_target)
        - speech_token: List[int] (audio tokens)            
        - audio_data: bytes (audio file data)

    Args:
        data: Iterable of {'src': parquet_path}
        mode: 'train' or 'inference'
        tts_data: Additional TTS data (unused for TOD)

    Yields:
        Sample dictionaries with multi-turn dialogue structure
    """
    for sample in data:
        assert 'src' in sample
        url = sample['src']
        try:
            for df in pq.ParquetFile(url).iter_batches(batch_size=64):
                df = df.to_pandas()
                for i in range(len(df)):
                    row = dict(df.loc[i])

                    turns = row.get('turns', [])
                    if isinstance(turns, str):
                        turns = json.loads(turns)

                    parsed_turns = []
                    for turn in turns:
                        if isinstance(turn, str):
                            parsed_turns.append(json.loads(turn))
                        else:
                            parsed_turns.append(turn)

                    out_sample = {
                        'utt': row.get('dialogue_id', 'unknown'),
                        'dialogue_id': row.get('dialogue_id', 'unknown'),
                        'tod_prompt': row.get('tod_prompt', ''),
                        'prompt_token': row.get('prompt_token', []),
                        'spk_embedding': row.get('spk_embedding', []),
                        'turns': parsed_turns,
                    }

                    yield out_sample

        except Exception as error:
            # Skipping the shard would silently use less data.
            raise RuntimeError(f'Could not read shard {url}: {error}') from error


def tod_tokenize(data, get_tokenizer, allowed_special, mode='train'):
    """
    Tokenize TOD prompts and multi-turn dialogue responses.

    Args:
        data: Iterable of samples with multi-turn structure
        get_tokenizer: Function to get tokenizer
        allowed_special: Allowed special tokens setting
        mode: 'train' or 'inference'

    Yields:
        Samples with tokenized fields
    """
    tokenizer = get_tokenizer() if callable(get_tokenizer) else get_tokenizer

    for sample in data:
        if 'prompt_token' not in sample:
            tod_prompt = sample.get('tod_prompt', '')
            sample['prompt_token'] = tokenizer.encode(tod_prompt, allowed_special=allowed_special)

        if 'turns' in sample:
            for turn in sample['turns']:
                if 'text_token' not in turn:
                    text_target = turn.get('text_target', turn.get('text', ''))
                    turn['text_token'] = tokenizer.encode(text_target, allowed_special=allowed_special)

        yield sample


def tod_maybe_empty_transcript(
    data,
    get_tokenizer,
    allowed_special,
    empty_transcript_prob: float = 0.0,
    enabled: bool = False,
    mode: str = 'train',
):
    """
    Randomly replace user transcripts with empty transcript markers:
    <|begin_of_transcript|><|end_of_transcript|>.

    This enables a mixed mode where the model learns to predict speech
    without generating transcript content.
    """
    if not enabled or empty_transcript_prob <= 0 or mode != 'train':
        for sample in data:
            yield sample
        return

    tokenizer = get_tokenizer() if callable(get_tokenizer) else get_tokenizer
    empty_tokens = tokenizer.encode(
        "<|begin_of_transcript|><|end_of_transcript|>",
        allowed_special=allowed_special,
    )

    for sample in data:
        turns = sample.get('turns', [])
        if turns:
            for turn in turns:
                if turn.get('role') == 'user' and random.random() < empty_transcript_prob:
                    turn['text_token'] = list(empty_tokens)
        yield sample


def tod_filter(
    data,
    token_max_length=500,
    token_min_length=1,
    max_turns=50,  # Maximum number of turns in dialogue
    mode='train'
):
    """
    Filter TOD samples based on length constraints.

    Args:
        data: Iterable of multi-turn dialogue samples
        token_max_length: Maximum token length per turn
        token_min_length: Minimum token length per turn
        max_turns: Maximum number of turns in dialogue
        mode: 'train' or 'inference'

    Yields:
        Filtered samples
    """
    for sample in data:
        reason = _why_dialogue_is_unusable(sample, token_max_length, token_min_length, max_turns)
        if reason is None:
            yield sample
        else:
            # A whole dialogue is left out, so say which one and why.
            logging.warning('Dropping dialogue %s: %s', sample.get('dialogue_id', sample.get('utt', '?')), reason)


def _why_dialogue_is_unusable(sample, token_max_length, token_min_length, max_turns):
    """The reason a dialogue cannot be used for training, or None if it can."""
    turns = sample.get('turns', [])
    if len(turns) == 0:
        return 'it has no turns'
    if len(turns) > max_turns:
        return f'it has {len(turns)} turns, more than {max_turns}'

    if 'prompt_token' in sample:
        length = len(sample['prompt_token'])
        if length < token_min_length or length > token_max_length:
            return f'its goal and profile take {length} tokens, outside {token_min_length}..{token_max_length}'

    for turn_idx, turn in enumerate(turns):
        # Every turn needs speech tokens, except a final user turn.
        if len(turn.get('speech_token') or []) == 0:
            if not (turn.get('role') == 'user' and turn_idx == len(turns) - 1):
                return f"turn {turn_idx} ({turn.get('role')}) has no speech tokens"

        if 'text_token' in turn:
            length = len(turn['text_token'])
            if length < token_min_length or length > token_max_length:
                return f'the text of turn {turn_idx} takes {length} tokens, outside {token_min_length}..{token_max_length}'
    return None


def tod_expand_turns(data, mode='train', gan=False, dpo=False):
    """
    Expand multi-turn dialogues into individual turn samples.

    Args:
        data: Iterable of dialogue samples

    Yields:
        Individual turn samples
    """
    for sample in data:
        prompt_token = sample['prompt_token']
        spk_embedding = sample.get('spk_embedding', None)
        turns = sample.get('turns', [])

        history_text_tokens = []
        history_speech_tokens = []

        for turn_idx, turn in enumerate(turns):
            role = turn['role']

            if role == 'user':
                speech = turn.get('speech_token', None)
                if speech is None or len(speech) == 0:
                    # Allow missing audio for last user turn (skip sample)
                    if turn_idx == len(turns) - 1:
                        continue
                    # Otherwise skip invalid user turn
                    continue
                yield {
                    'prompt_token': prompt_token,
                    'spk_embedding': spk_embedding,
                    'history_text_tokens': [t.copy() for t in history_text_tokens],
                    'history_speech_tokens': [t.copy() for t in history_speech_tokens],
                    'user_text_token': turn.get('text_token', []),
                    'speech_token': turn.get('speech_token', []),
                    'interrupt_labels': None,
                    'utt': f"{sample.get('utt', sample.get('dialogue_id', ''))}_{turn_idx}",
                }

            elif role == 'assistant':
                asst_speech = turn.get('speech_token', [])
                if asst_speech:
                    has_bargein = '<bargein>' in turn.get('text', '')
                    interrupt_window = 6
                    interrupt_labels = [0] * len(asst_speech)  # 0 = listen
                    start_idx = max(0, len(asst_speech) - interrupt_window)
                    label_val = 2 if has_bargein else 1  # 2=bargein, 1=finished
                    for i in range(start_idx, len(asst_speech)):
                        interrupt_labels[i] = label_val

                    utt_suffix = "_barge" if has_bargein else "_turnend"

                    yield {
                        'prompt_token': prompt_token,
                        'spk_embedding': spk_embedding,
                        'history_text_tokens': [t.copy() for t in history_text_tokens],
                        'history_speech_tokens': [t.copy() for t in history_speech_tokens],
                        'user_text_token': [],
                        'speech_token': asst_speech,
                        'interrupt_labels': interrupt_labels,
                        'utt': f"{sample.get('utt', sample.get('dialogue_id', ''))}_{turn_idx}{utt_suffix}",
                    }

            if role == 'user':
                if 'text_token' in turn and 'speech_token' in turn and len(turn['speech_token']) > 0:
                    history_text_tokens.append(turn['text_token'])
                    history_speech_tokens.append(turn['speech_token'])
            elif role == 'assistant':
                if 'speech_token' in turn and len(turn['speech_token']) > 0:
                    history_text_tokens.append([])
                    history_speech_tokens.append(turn['speech_token'])


def tod_padding(data, use_spk_embedding=False, mode='train', gan=False, dpo=False):
    """
    Pad TOD batch samples with multi-turn dialogue structure.

    For TOD User Simulator Stage 2 (speech training):
    - Converts each user turn in a dialogue into a separate training sample
    - History includes both text and speech tokens from previous turns
    - Each turn sequence: <transcript>text</transcript><audio>speech</audio>

    Output batch contains:
    - prompt_token: Goal + profile tokens
    - history_text_tokens: List of text token lists from previous turns
    - history_speech_tokens: List of speech token lists from previous turns
    - user_text_token: Current user utterance text tokens
    - speech_token: Current user utterance speech tokens

    Args:
        data: Iterable of batched samples (each sample has multi-turn structure)
        use_spk_embedding: Whether to use speaker embedding
        mode: 'train' or 'inference'
        gan: Unused, kept for compatibility
        dpo: Unused, kept for compatibility

    Yields:
        Padded batch dictionaries with expanded samples (one per user turn)
    """
    for batch in data:
        assert isinstance(batch, list)

        # Samples must already be single turns (see tod_expand_turns).
        if batch and 'turns' in batch[0]:
            raise ValueError('tod_padding got whole dialogues; run tod_expand_turns before it')
        expanded_samples = []
        for sample in batch:
            expanded_samples.append({
                'prompt_token': sample.get('prompt_token', []),
                'spk_embedding': sample.get('spk_embedding', None),
                'history_text_tokens': sample.get('history_text_tokens', []),
                'history_speech_tokens': sample.get('history_speech_tokens', []),
                'user_text_token': sample.get('user_text_token', []),
                'speech_token': sample.get('speech_token', []),
                'interrupt_labels': sample.get('interrupt_labels', None),
                'utt': sample.get('utt', ''),
            })

        if not expanded_samples:
            continue

        prompt_token = [torch.tensor(s['prompt_token'], dtype=torch.int32) for s in expanded_samples]
        prompt_token_len = torch.tensor([t.size(0) for t in prompt_token], dtype=torch.int32)
        prompt_token = pad_sequence(prompt_token, batch_first=True, padding_value=0)

        history_text_tokens = [s['history_text_tokens'] for s in expanded_samples]

        history_speech_tokens = [s['history_speech_tokens'] for s in expanded_samples]

        user_text_token = [torch.tensor(s['user_text_token'], dtype=torch.int32) for s in expanded_samples]
        user_text_token_len = torch.tensor([t.size(0) for t in user_text_token], dtype=torch.int32)
        user_text_token = pad_sequence(user_text_token, batch_first=True, padding_value=0)

        speech_token = [torch.tensor(s['speech_token'], dtype=torch.int32) for s in expanded_samples]
        speech_token_len = torch.tensor([t.size(0) for t in speech_token], dtype=torch.int32)
        speech_token = pad_sequence(speech_token, batch_first=True, padding_value=0)

        if use_spk_embedding and any(s.get('spk_embedding') is not None for s in expanded_samples):
            spk_embedding_list = []
            for s in expanded_samples:
                if s.get('spk_embedding') is not None:
                    spk_embedding_list.append(torch.tensor(s['spk_embedding'], dtype=torch.float32))
                else:
                    # If speaker embedding is missing, use zero vector
                    # Assuming 192-dim speaker embedding (CosyVoice default)
                    spk_embedding_list.append(torch.zeros(192, dtype=torch.float32))
            spk_embedding = torch.stack(spk_embedding_list, dim=0)
        else:
            spk_embedding = None

        has_interrupt = any(s.get('interrupt_labels') is not None for s in expanded_samples)
        if has_interrupt:
            interrupt_labels_list = []
            for s in expanded_samples:
                if s.get('interrupt_labels') is not None:
                    interrupt_labels_list.append(torch.tensor(s['interrupt_labels'], dtype=torch.long))
                else:
                    interrupt_labels_list.append(torch.full((len(s['speech_token']),), IGNORE_ID, dtype=torch.long))
            interrupt_labels = pad_sequence(interrupt_labels_list, batch_first=True, padding_value=IGNORE_ID)
        else:
            interrupt_labels = None

        output_batch = {
            'prompt_token': prompt_token,
            'prompt_token_len': prompt_token_len,
            'history_text_tokens': history_text_tokens,  # List[List[List[int]]]
            'history_speech_tokens': history_speech_tokens,  # List[List[List[int]]]
            'user_text_token': user_text_token,
            'user_text_token_len': user_text_token_len,
            'speech_token': speech_token,
            'speech_token_len': speech_token_len,
            'utts': [s['utt'] for s in expanded_samples],
        }

        if spk_embedding is not None:
            output_batch['spk_embedding'] = spk_embedding

        if interrupt_labels is not None:
            output_batch['interrupt_labels'] = interrupt_labels

        yield output_batch


def format_user_profile(speaker: Dict[str, Any]) -> str:
    """
    Format user profile from speaker information.

    Uses only gender and target_demographic (category, cohort) from speaker data.

    Args:
        speaker: Speaker dictionary with 'sex' and 'target_demographic' keys

    Returns:
        Formatted profile string for instruction
    """
    if not speaker:
        return "You are a user participating in a task-oriented dialogue."

    gender = speaker.get('sex', 'unknown')
    target_demo = speaker.get('target_demographic', {})

    category = target_demo.get('category', 'unknown')
    cohort = target_demo.get('cohort', 'unknown')

    profile = f"You are a {gender} speaker from the {category} demographic, in the {cohort} age group."

    return profile


def shuffle(data, shuffle_size=10000, mode='train'):
    """Shuffle locally, within a buffer of `shuffle_size` samples."""
    buf = []
    for sample in data:
        buf.append(sample)
        if len(buf) >= shuffle_size:
            random.shuffle(buf)
            for x in buf:
                yield x
            buf = []
    random.shuffle(buf)
    for x in buf:
        yield x


def batch(data, batch_type='static', batch_size=16, mode='train', gan=False, dpo=False):
    """Group samples into lists of `batch_size`. `gan` and `dpo` are accepted
    because the dataset wrapper passes them to every pipeline; they are unused."""
    if batch_type != 'static':
        raise ValueError(f'Unsupported batch type {batch_type!r}; only static batches are supported')
    buf = []
    for sample in data:
        buf.append(sample)
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if len(buf) > 0:
        yield buf
