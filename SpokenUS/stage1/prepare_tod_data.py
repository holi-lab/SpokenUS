#!/usr/bin/env python3
"""
Prepare TOD (Task-Oriented Dialogue) data for multi-turn dialogue SFT.

This script converts TOD dialogue JSON/JSONL files into multi-turn chat format:
{
    "messages": [
        {"role": "system", "content": "goal + profile"},
        {"role": "user", "content": "user utterance"},
        {"role": "assistant", "content": "assistant response"},
        ...
    ]
}
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Any
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spokenus.prompts import SYSTEM_PROMPT  # noqa: E402


def format_user_profile(speaker: Dict[str, Any]) -> str:
    """
    Format user profile from speaker information.

    Uses gender and target_demographic (category, cohort) from speaker data.

    Args:
        speaker: Speaker dictionary with 'sex' and 'target_demographic' keys

    Returns:
        Formatted profile string
    """
    if not speaker:
        return "You are a user participating in a task-oriented dialogue."

    gender = speaker.get('sex', 'unknown')
    target_demo = speaker.get('target_demographic', {})

    category = target_demo.get('category', 'unknown')
    cohort = target_demo.get('cohort', 'unknown')

    profile = f"You are a {gender} speaker from the {category} demographic, in the {cohort} age group."

    return profile


def format_goal(goal: Dict[str, Any]) -> str:
    """
    Extract goal text from goal dictionary.

    Args:
        goal: Goal dictionary with 'text' key

    Returns:
        Goal text string
    """
    return goal.get('text', '')


def dialogue_to_chat_format(
    dialogue: Dict[str, Any],
    include_emotions: bool = False,
    user_only: bool = False,
    use_transcript_markers: bool = True,
) -> Dict[str, Any]:
    """
    Convert a single TOD dialogue to chat message format.

    Creates a multi-turn conversation with system prompt (goal + profile).

    Args:
        dialogue: Complete dialogue JSON
        include_emotions: Whether to include emotion tags in user utterances
        user_only: If True, only include user turns (for user simulator training)
        use_transcript_markers: Whether to wrap text with transcript markers

    Returns:
        Dictionary with 'messages' list and metadata
    """
    dialogue_id = dialogue.get('dialogue_id', 'unknown')
    goal = dialogue.get('goal', {})
    turns = dialogue.get('turns', [])
    speaker = dialogue.get('speaker', {})

    goal_text = format_goal(goal)
    profile_text = format_user_profile(speaker)

    # NOTE the trailing newline and four spaces are part of the system message
    # the Stage 1 model was trained with; keep them.
    system_content = SYSTEM_PROMPT + "\n    "

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user_goal", "content": goal_text},
        {"role": "user_profile", "content": profile_text}
    ]

    for turn in turns:
        role = turn.get('role', 'unknown')

        # Skip <EOD> markers
        text = turn.get('text', '').strip()

        if role == 'user':
            # Use tagged version with disfluencies if available
            text = turn.get('tagged', text)

            if include_emotions and 'emotion' in turn:
                emotion_name = turn['emotion'].get('name', '')
                if emotion_name:
                    text = f"<|{emotion_name}|>{text}"

            if use_transcript_markers:
                text = f"<|begin_of_transcript|>{text}<|end_of_transcript|>"

            messages.append({"role": "user", "content": text})

        elif role == 'assistant' and not user_only:
            if use_transcript_markers:
                text = f"<|begin_of_transcript|>{text}<|end_of_transcript|>"

            # Include assistant turns unless user_only mode
            messages.append({"role": "assistant", "content": text})

    return {
        "dialogue_id": dialogue_id,
        "messages": messages
    }


def load_jsonl(file_path: Path) -> List[Dict[str, Any]]:
    """
    Load JSONL file (one JSON object per line).

    Args:
        file_path: Path to JSONL file

    Returns:
        List of parsed JSON objects
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def load_json(file_path: Path) -> List[Dict[str, Any]]:
    """
    Load JSON file (can be a single object or array).

    Args:
        file_path: Path to JSON file

    Returns:
        List of parsed JSON objects
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, dict):
        return [data]
    return data


def main():
    parser = argparse.ArgumentParser(
        description="Convert TOD dialogue data to multi-turn chat format for SFT"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input JSON/JSONL file containing TOD dialogues"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output JSON file"
    )
    parser.add_argument(
        "--include-emotions",
        action="store_true",
        help="Include emotion tags in user utterances"
    )
    parser.add_argument(
        "--user-only",
        action="store_true",
        help="Only include user turns (for user simulator training)"
    )
    parser.add_argument(
        "--output-jsonl",
        action="store_true",
        help="Output as JSONL format (one dialogue per line)"
    )
    parser.add_argument(
        "--no-transcript-markers",
        dest="use_transcript_markers",
        action="store_false",
        default=True,
        help="Don't use transcript markers (default: use markers)"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading dialogues from {input_path}...")
    if input_path.suffix == '.jsonl':
        dialogues = load_jsonl(input_path)
    else:
        dialogues = load_json(input_path)

    print(f"Loaded {len(dialogues)} dialogues")

    print("Converting to chat format...")
    chat_samples = []
    for dialogue in dialogues:
        chat_sample = dialogue_to_chat_format(
            dialogue,
            include_emotions=args.include_emotions,
            user_only=args.user_only,
            use_transcript_markers=args.use_transcript_markers,
        )

        # Only include dialogues with at least one user turn
        if len(chat_sample['messages']) > 1:  # system + at least 1 turn
            chat_samples.append(chat_sample)

    print(f"Generated {len(chat_samples)} chat samples from {len(dialogues)} dialogues")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.output_jsonl:
        with open(output_path, 'w', encoding='utf-8') as f:
            for sample in chat_samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    else:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chat_samples, f, indent=2, ensure_ascii=False)

    print(f"Saved chat data to {output_path}")

    if chat_samples:
        total_turns = sum(len(s['messages']) - 1 for s in chat_samples)  # -1 for system message
        avg_turns = total_turns / len(chat_samples)

        print("\nStatistics:")
        print(f"  - Total turns: {total_turns}")
        print(f"  - Average turns per dialogue: {avg_turns:.2f}")
        print("\nFirst sample preview:")
        first_sample = chat_samples[0]
        print(f"  Dialogue ID: {first_sample['dialogue_id']}")
        print(f"  Number of messages: {len(first_sample['messages'])}")
        print(f"  First user message: {first_sample['messages'][1]['content'] if len(first_sample['messages']) > 1 else 'N/A'}")


if __name__ == "__main__":
    main()
