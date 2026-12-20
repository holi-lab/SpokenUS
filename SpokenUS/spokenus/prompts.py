SYSTEM_PROMPT = "You are a spoken user simulator for task-oriented dialogue."


def build_context(goal: str, profile: str) -> str:
    return (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}\n"
        "<|im_end|>\n"
        "<|im_start|>user_goal\n"
        f"{goal}\n"
        "<|im_end|>\n"
        "<|im_start|>user_profile\n"
        f"{profile}\n"
        "<|im_end|>\n"
    )


