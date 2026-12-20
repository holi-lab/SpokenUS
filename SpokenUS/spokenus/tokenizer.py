from functools import lru_cache
import torch
from transformers import AutoTokenizer

STAGE1_TOKENS = [
    '<|begin_of_transcript|>', '<|end_of_transcript|>', '<|begin_of_audio|>',
    '<|neutral|>', '<|satisfied|>', '<|dissatisfied|>', '<|fearful|>',
    '<|excited|>', '<|apologetic|>', '<|abusive|>',
    '[DM]', '[FP]', '[EDIT]', '[RST]', '[COR]', '[REP]',
]


class Stage1Tokenizer:
    def __init__(self, token_path, skip_special_tokens=True):
        self.tokenizer = AutoTokenizer.from_pretrained(token_path)
        self.skip_special_tokens = skip_special_tokens

        ids = [self.tokenizer.convert_tokens_to_ids(token) for token in STAGE1_TOKENS]
        missing = [token for token, token_id in zip(STAGE1_TOKENS, ids)
                   if token_id is None or token_id == self.tokenizer.unk_token_id]
        if missing:
            raise ValueError(
                f'{token_path} is not the Stage 1 tokenizer: it has no single token for {missing}')
        if ids != list(range(ids[0], ids[0] + len(ids))):
            raise ValueError(
                f'{token_path} is not the Stage 1 tokenizer: its special tokens are numbered '
                f'{dict(zip(STAGE1_TOKENS, ids))}, not consecutively in the Stage 1 order')

    def encode(self, text, **kwargs):
        tokens = self.tokenizer([text], return_tensors="pt")
        return tokens["input_ids"][0].cpu().tolist()

    def decode(self, tokens):
        tokens = torch.tensor(tokens, dtype=torch.int64)
        return self.tokenizer.batch_decode([tokens], skip_special_tokens=self.skip_special_tokens)[0]


@lru_cache(maxsize=None)
def load_stage1_tokenizer(token_path: str, skip_special_tokens: bool) -> Stage1Tokenizer:
    return Stage1Tokenizer(token_path=token_path, skip_special_tokens=skip_special_tokens)
