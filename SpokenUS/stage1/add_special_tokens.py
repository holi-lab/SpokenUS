from transformers import PreTrainedTokenizer


TRANSCRIPT_TOKENS = [
    "<|begin_of_transcript|>",
    "<|end_of_transcript|>",
]

AUDIO_TOKENS = [
    "<|begin_of_audio|>",
]

# Emotion tags based on common emotions in TOD datasets
EMOTION_TOKENS = [
    "<|neutral|>",
    "<|satisfied|>",
    "<|dissatisfied|>",
    "<|fearful|>",
    "<|excited|>",
    "<|apologetic|>",
    "<|abusive|>"
]


DISFLUENCY_TOKENS = [
    "[DM]",
    "[FP]",
    "[EDIT]",
    "[RST]",
    "[COR]",
    "[REP]"
]

ALL_SPECIAL_TOKENS = (
    TRANSCRIPT_TOKENS +
    AUDIO_TOKENS +
    EMOTION_TOKENS +
    DISFLUENCY_TOKENS
)


def add_special_tokens_to_tokenizer(
    tokenizer: PreTrainedTokenizer,
    add_transcript: bool = True,
    add_audio: bool = True,
    add_emotion: bool = True,
    add_disfluency: bool = True,
) -> int:
    """
    Add special tokens to tokenizer.

    Args:
        tokenizer: The tokenizer to add tokens to
        add_transcript: Whether to add transcript markers
        add_audio: Whether to add audio markers
        add_emotion: Whether to add emotion tags
        add_disfluency: Whether to add disfluency markers

    Returns:
        Number of tokens added
    """
    tokens_to_add = []

    if add_transcript:
        tokens_to_add.extend(TRANSCRIPT_TOKENS)

    if add_audio:
        tokens_to_add.extend(AUDIO_TOKENS)

    if add_emotion:
        tokens_to_add.extend(EMOTION_TOKENS)

    if add_disfluency:
        tokens_to_add.extend(DISFLUENCY_TOKENS)

    if not tokens_to_add:
        return 0

    num_added = tokenizer.add_special_tokens({
        'additional_special_tokens': tokens_to_add
    })

    print(f"Added {num_added} special tokens to tokenizer")
    print(f"New vocabulary size: {len(tokenizer)}")

    return num_added


def get_emotion_token(emotion_name: str) -> str:
    """
    Get emotion token from emotion name.

    Args:
        emotion_name: Name of emotion (e.g., "neutral", "satisfied")

    Returns:
        Emotion token string
    """
    return f"<|{emotion_name}|>"


def wrap_with_transcript_markers(text: str) -> str:
    """
    Wrap text with transcript markers.

    Args:
        text: The text to wrap

    Returns:
        Text wrapped with <begin_of_transcript> and <end_of_transcript>
    """
    return f"<|begin_of_transcript|>{text}<|end_of_transcript|>"

