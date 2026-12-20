# Derived from CosyVoice (https://github.com/FunAudioLLM/CosyVoice),
# Apache License 2.0, Copyright (c) 2024 Alibaba Inc. Modified for SpokenUS.
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, unpad_sequence
from typing import Dict, Iterable, Optional, Callable, List, Tuple
from transformers import AutoModelForCausalLM

from spokenus.vendor.cosyvoice.utils.common import IGNORE_ID
from spokenus.vendor.cosyvoice.utils.common import th_accuracy
from spokenus.vendor.cosyvoice.utils.common import left_pad_sequence
from spokenus.vendor.cosyvoice.utils.file_utils import logging
from spokenus.vendor.cosyvoice.utils.mask import make_left_pad_mask


class Qwen25Encoder(nn.Module):
    """
    Qwen2.5/Qwen3 Encoder for TOD User Simulator
    Compatible with Qwen2.5-3B and Qwen3 models
    """
    def __init__(self, pretrain_path: str, tokenizer):
        super().__init__()
        self.model = AutoModelForCausalLM.from_pretrained(pretrain_path, trust_remote_code=True)
        self.tokenizer = tokenizer

        # The backbone must be the Stage 1 model: its text embedding table already has
        # one row per token of the Stage 1 tokenizer, so nothing is resized here.
        vocab_size = len(tokenizer.tokenizer)
        embedding_rows = self.model.get_input_embeddings().weight.size(0)
        if embedding_rows != vocab_size:
            raise ValueError(
                f'{pretrain_path} is not the Stage 1 model: its text embedding has {embedding_rows} rows, '
                f'but the Stage 1 tokenizer has {vocab_size} tokens')

        # Enable gradient checkpointing to save memory (non-reentrant for DDP stability)
        try:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            self.model.gradient_checkpointing_enable()

    def forward(self, xs: torch.Tensor, xs_lens: torch.Tensor):
        T = xs.size(1)
        # Use left-padding mask (padding at start, real tokens at end)
        masks = ~make_left_pad_mask(xs_lens, T)
        outs = self.model(
            inputs_embeds=xs,
            attention_mask=masks,
            output_hidden_states=True,
            return_dict=True,
        )
        return outs.hidden_states[-1], masks.unsqueeze(1)

    def forward_one_step(self, xs, masks, cache=None):
        input_masks = masks[:, -1, :]
        outs = self.model(
            inputs_embeds=xs,
            attention_mask=input_masks,
            output_hidden_states=True,
            return_dict=True,
            use_cache=True,
            past_key_values=cache,
        )
        xs = outs.hidden_states[-1]
        new_cache = outs.past_key_values
        return xs, new_cache


class TODUserSimulatorLM(nn.Module):
    """
    Final TOD User Simulator LM

    Design summary:
    - text-first: main mode
        TEXT -> <begin_of_audio> -> SPEECH -> <end_of_audio> -> <im_end>
    - interrupt (barge-in): ALWAYS-ON auxiliary head
    """

    def __init__(
        self,
        llm_input_size: int,
        llm_output_size: int,
        speech_token_size: int,
        llm: nn.Module,
        sampling: Callable,
        text_sampling: Optional[Callable] = None,
        interrupt_weight: float = 1,
        max_context_len: Optional[int] = 4096,
        loss_weighting_method: str = "token_weighted",  # "token_weighted" | "uncertainty"
        speech_alpha: float = 1.0,  # Weight for speech tokens (>1 = boost speech)
    ):
        super().__init__()

        self.llm = llm
        self.sampling = sampling
        # Sampler for transcript tokens, called with the scores only. None means
        # the speech sampler, repetition rule included, is used for text as well.
        self.text_sampling = text_sampling
        self.interrupt_weight = interrupt_weight
        self.max_context_len = max_context_len
        self.loss_weighting_method = loss_weighting_method
        self.speech_alpha = speech_alpha
        if self.max_context_len is None:
            self.max_context_len = getattr(self.llm.model.config, "max_position_embeddings", None)
        if self.max_context_len is None:
            self.max_context_len = getattr(self.llm.model.config, "max_seq_len", None)

        self.sos = speech_token_size + 0
        self.end_of_audio = speech_token_size + 1
        self.speech_vocab_size = speech_token_size + 2

        self.speech_embedding = nn.Embedding(self.speech_vocab_size, llm_input_size)
        self.llm_decoder = nn.Linear(llm_output_size, self.speech_vocab_size, bias=False)

        self.speech_loss = nn.CrossEntropyLoss(
            ignore_index=IGNORE_ID,
            reduction='sum'  # Sum for proper multi-task normalization
        )

        self.text_vocab_size = self.llm.model.config.vocab_size
        self.text_loss = nn.CrossEntropyLoss(
            ignore_index=IGNORE_ID,
            reduction='sum'  # Sum for proper multi-task normalization
        )

        tok = self.llm.tokenizer.tokenizer
        self.text_begin_of_audio = tok.convert_tokens_to_ids("<|begin_of_audio|>")
        self.text_begin_of_transcript = tok.convert_tokens_to_ids("<|begin_of_transcript|>")
        self.text_end_of_transcript = tok.convert_tokens_to_ids("<|end_of_transcript|>")
        self.text_im_start = tok.convert_tokens_to_ids("<|im_start|>")
        self.text_im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.text_role_user = tok.convert_tokens_to_ids("user")
        self.text_role_assistant = tok.convert_tokens_to_ids("assistant")
        unk = tok.unk_token_id
        if self.text_role_user == unk or self.text_role_assistant == unk:
            raise ValueError("role token mapped to UNK; check tokenizer/chat template")


        self.interrupt_head = nn.Linear(llm_output_size, 3, bias=False)  # 0=listen, 1=finished, 2=bargein
        self.interrupt_loss = nn.CrossEntropyLoss(ignore_index=IGNORE_ID)


        if self.loss_weighting_method == "token_weighted":
            pass
        elif self.loss_weighting_method == "uncertainty":
            # Uncertainty-aware weighting: learns task-dependent uncertainty
            self.log_var_text = nn.Parameter(torch.zeros(1))
            self.log_var_speech = nn.Parameter(torch.zeros(1))
        else:
            raise ValueError(
                f"Unknown loss_weighting_method: {self.loss_weighting_method}. "
                "Choose from: 'token_weighted', 'uncertainty'")

    def history_turn_embeddings(self, role, text_token, speech_token, device):
        """Embeddings of one past turn, as the model sees it in its context.

        User turn:      <|im_start|> user <|begin_of_transcript|> text <|end_of_transcript|>
                        <|begin_of_audio|> speech <end_of_audio> <|im_end|>
        Assistant turn: <|im_start|> assistant <|begin_of_audio|> speech <end_of_audio> <|im_end|>

        The transcript markers are added here; if text_token already carries
        them they are not doubled. A user turn without transcript keeps the two
        markers with nothing between them.
        """
        embed_text = self.llm.model.model.embed_tokens

        def text_ids(ids):
            return embed_text(torch.tensor(ids, dtype=torch.long, device=device))

        parts = []
        if role == "user":
            text_token = list(text_token)
            if text_token and text_token[0] == self.text_begin_of_transcript:
                text_token = text_token[1:]
            if text_token and text_token[-1] == self.text_end_of_transcript:
                text_token = text_token[:-1]
            parts.append(text_ids(
                [self.text_im_start, self.text_role_user, self.text_begin_of_transcript]
                + text_token
                + [self.text_end_of_transcript, self.text_begin_of_audio]))
        else:
            parts.append(text_ids([self.text_im_start, self.text_role_assistant, self.text_begin_of_audio]))

        speech = torch.as_tensor(speech_token, dtype=torch.long, device=device).flatten()
        parts.append(self.speech_embedding(speech))
        parts.append(self.speech_embedding.weight[self.end_of_audio].unsqueeze(0))
        parts.append(text_ids([self.text_im_end]))
        return torch.cat(parts, dim=0)

    def sample_text_token(self, scores, decoded_text, sampling=25):
        """Draw the next transcript token.

        The speech sampler redraws from the whole vocabulary when a token
        recurs within its window, which keeps speech from stalling. Words recur
        within a few tokens all the time, so text has its own sampler.
        """
        if self.text_sampling is not None:
            return self.text_sampling(scores)
        return self.sampling(scores, decoded_text, sampling)

    def _truncate_lm_inputs(
        self,
        lm_input: torch.Tensor,
        lm_target: torch.Tensor,
        lm_len: torch.Tensor,
        text_mask: torch.Tensor,
        lm_interrupt_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Truncate left-padded sequences to max_context_len.

        With left-padding, truncation is O(1) slice operation (no unpad/repad needed).
        """
        if self.max_context_len is None:
            return lm_input, lm_target, lm_len, text_mask, lm_interrupt_labels
        max_len = int(self.max_context_len)
        if max_len <= 0 or lm_input.size(1) <= max_len:
            return lm_input, lm_target, lm_len, text_mask, lm_interrupt_labels

        # Simple slice from the end (keeps most recent context)
        device = lm_input.device
        lm_input = lm_input[:, -max_len:]
        lm_target = lm_target[:, -max_len:]
        text_mask = text_mask[:, -max_len:]
        lm_interrupt_labels = lm_interrupt_labels[:, -max_len:]
        lm_len = torch.minimum(lm_len, torch.tensor(max_len, device=device, dtype=torch.long))

        return lm_input, lm_target, lm_len, text_mask, lm_interrupt_labels

    def prepare_text_first(
        self,
        sos_emb: torch.Tensor,
        text_emb: torch.Tensor,
        text_len: torch.Tensor,
        user_text_token: torch.Tensor,
        user_text_len: torch.Tensor,
        speech_token: torch.Tensor,
        speech_emb: torch.Tensor,
        speech_len: torch.Tensor,
        interrupt_labels: Optional[torch.Tensor] = None,
    ):
        device = text_emb.device

        text_role_user_tensor = torch.tensor([self.text_role_user], device=device)
        text_begin_of_transcript_tensor = torch.tensor([self.text_begin_of_transcript], device=device)
        text_end_of_transcript_tensor = torch.tensor([self.text_end_of_transcript], device=device)
        text_begin_of_audio_tensor = torch.tensor([self.text_begin_of_audio], device=device)
        text_im_end_tensor = torch.tensor([self.text_im_end], device=device)
        end_of_audio_tensor = torch.tensor([self.end_of_audio], device=device)

        text_list = unpad_sequence(text_emb, text_len.cpu(), batch_first=True)
        ut_list = unpad_sequence(user_text_token, user_text_len.cpu(), batch_first=True)
        sp_list = unpad_sequence(speech_token, speech_len.cpu(), batch_first=True)
        sp_emb_list = unpad_sequence(speech_emb, speech_len.cpu(), batch_first=True)

        if interrupt_labels is not None:
            int_list = unpad_sequence(interrupt_labels, speech_len.cpu(), batch_first=True)
        else:
            int_list = [None] * len(sp_list)

        lm_input_list, lm_target_list, text_mask_list, lm_interrupt_list = [], [], [], []
        empty_text_flags = []

        for te, ut, sp, sp_e, int_lbl in zip(text_list, ut_list, sp_list, sp_emb_list, int_list):
            parts, targets, masks, interrupt_targets = [], [], [], []

            def ctx(e):
                parts.append(e)
                targets.append(torch.full((e.size(0),), IGNORE_ID, device=device))
                masks.append(torch.zeros((e.size(0),), dtype=torch.bool, device=device))
                interrupt_targets.append(torch.full((e.size(0),), IGNORE_ID, device=device, dtype=torch.long))

            def pred(e, t, is_text, int_lbl_val=None):
                parts.append(e)
                targets.append(t)
                masks.append(torch.full((e.size(0),), is_text, device=device))
                if int_lbl_val is not None:
                    interrupt_targets.append(int_lbl_val)
                else:
                    interrupt_targets.append(torch.full((e.size(0),), IGNORE_ID, device=device, dtype=torch.long))

            ctx(sos_emb)
            ctx(te)

            # User: <|im_start|><|role_user|><|begin_of_transcript|>text<|end_of_transcript|><|begin_of_audio|>speech<|end_of_audio|><|im_end|>
            # Assistant: <|im_start|><|role_assistant|><|begin_of_audio|>speech<|end_of_audio|><|im_end|>

            if len(ut) > 0:
                im_start_emb = self.llm.model.model.embed_tokens.weight[self.text_im_start].unsqueeze(0)
                pred(im_start_emb, text_role_user_tensor, True)

                role_user_emb = self.llm.model.model.embed_tokens.weight[self.text_role_user].unsqueeze(0)
                pred(role_user_emb, text_begin_of_transcript_tensor, True)

                bot_emb = self.llm.model.model.embed_tokens.weight[self.text_begin_of_transcript].unsqueeze(0)

                if ut.numel() > 0 and ut[0].item() == self.text_begin_of_transcript:
                    ut = ut[1:]
                if ut.numel() > 0 and ut[-1].item() == self.text_end_of_transcript:
                    ut = ut[:-1]
                if ut.numel() == 0:
                    empty_text_flags.append(1)  # 1 = empty text user turn
                    # Empty transcript: all text markers as context, skip text prediction
                    # Mode is determined at inference time, model doesn't learn to generate <|eot|>
                    ctx(bot_emb)  # <|begin_of_transcript|> as context
                    eot_emb = self.llm.model.model.embed_tokens.weight[self.text_end_of_transcript].unsqueeze(0)
                    ctx(eot_emb)  # <|end_of_transcript|> as context
                    boa_emb = self.llm.model.model.embed_tokens.weight[self.text_begin_of_audio].unsqueeze(0)
                    # <|begin_of_audio|> → speech[0] (start prediction from here)
                    pred(boa_emb, torch.tensor([sp[0].item()], device=device), False)
                else:
                    empty_text_flags.append(0)  # 0 = full text user turn
                    # <|begin_of_transcript|> → ut[0]
                    pred(bot_emb, torch.tensor([ut[0].item()], device=device), True)
                    # ut[0..N-1] → ut[1..N-1] + <|end_of_transcript|>
                    ut_emb = self.llm.model.model.embed_tokens(ut.unsqueeze(0)).squeeze(0)
                    pred(ut_emb, torch.cat([ut[1:], text_end_of_transcript_tensor]), True)

                    eot_emb = self.llm.model.model.embed_tokens.weight[self.text_end_of_transcript].unsqueeze(0)
                    # <|end_of_transcript|> → <|begin_of_audio|>
                    pred(eot_emb, text_begin_of_audio_tensor, True)

                    boa_emb = self.llm.model.model.embed_tokens.weight[self.text_begin_of_audio].unsqueeze(0)
                    pred(boa_emb, torch.tensor([sp[0].item()], device=device), False)

                pred(sp_e, torch.cat([sp[1:], end_of_audio_tensor]), False)

                # end_of_audio → im_end (TEXT) - train on this for user turns
                eoa_emb = self.speech_embedding.weight[self.end_of_audio].unsqueeze(0)
                pred(eoa_emb, text_im_end_tensor, True)
            else:
                # Use -1 to mark assistant turns (excluded from empty/full split)
                empty_text_flags.append(-1)
                # All assistant turn tokens are CONTEXT ONLY (no loss on generation)
                im_start_emb = self.llm.model.model.embed_tokens.weight[self.text_im_start].unsqueeze(0)
                ctx(im_start_emb)

                role_asst_emb = self.llm.model.model.embed_tokens.weight[self.text_role_assistant].unsqueeze(0)
                ctx(role_asst_emb)

                boa_emb = self.llm.model.model.embed_tokens.weight[self.text_begin_of_audio].unsqueeze(0)
                ctx(boa_emb)

                # SPEECH (context only for generation, but with interrupt labels for detection)
                if int_lbl is not None:
                    if len(int_lbl) != len(sp_e):
                        logging.warning(f"Interrupt label length mismatch: {len(int_lbl)} != {len(sp_e)}")

                    num_tokens = sp_e.size(0)

                    parts.append(sp_e)

                    targets.append(torch.full((num_tokens,), IGNORE_ID, device=device, dtype=torch.long))

                    masks.append(torch.zeros(num_tokens, dtype=torch.bool, device=device))

                    actual_len = min(num_tokens, len(int_lbl))
                    int_labels = torch.full((num_tokens,), IGNORE_ID, device=device, dtype=torch.long)
                    int_labels[:actual_len] = int_lbl[:actual_len]
                    interrupt_targets.append(int_labels)
                else:
                    ctx(sp_e)

                # end_of_audio → im_end (TEXT) - context only for assistant turns
                eoa_emb = self.speech_embedding.weight[self.end_of_audio].unsqueeze(0)
                ctx(eoa_emb)

            lm_input_list.append(torch.cat(parts, dim=0))             # (Li, D)
            lm_target_list.append(torch.cat(targets, dim=0))          # (Li,)
            text_mask_list.append(torch.cat(masks, dim=0))            # (Li,)
            lm_interrupt_list.append(torch.cat(interrupt_targets, dim=0))  # (Li,)

        # Compute true (unpadded) lengths BEFORE padding.
        # If you compute lengths after pad_sequence, every sample will look like Lmax.
        lm_len = torch.tensor([x.size(0) for x in lm_input_list], device=device, dtype=torch.long)

        # Now LEFT-pad to (B, Lmax, D) / (B, Lmax) - padding at the start for easy truncation
        lm_input = left_pad_sequence(lm_input_list, batch_first=True, padding_value=0.0)
        lm_target = left_pad_sequence(lm_target_list, batch_first=True, padding_value=IGNORE_ID)
        text_mask = left_pad_sequence(text_mask_list, batch_first=True, padding_value=False)
        lm_interrupt_labels = left_pad_sequence(lm_interrupt_list, batch_first=True, padding_value=IGNORE_ID)
        empty_text_mask = torch.tensor(empty_text_flags, dtype=torch.long, device=device)
 
        return lm_input, lm_target, lm_len, text_mask, lm_interrupt_labels, empty_text_mask

    def forward(self, batch: Dict, device: torch.device):
        sos_emb = self.speech_embedding.weight[self.sos].unsqueeze(0).to(device)

        prompt_emb = self.llm.model.model.embed_tokens(batch["prompt_token"].to(device))
        prompt_len = batch["prompt_token_len"].to(device)

        text_emb_list = []
        text_len_list = []

        for batch_idx in range(prompt_emb.size(0)):
            ctx_parts = []


            ctx_parts.append(prompt_emb[batch_idx, :prompt_len[batch_idx]])

            history_texts = batch["history_text_tokens"][batch_idx]  # List[List[int]]
            history_speeches = batch["history_speech_tokens"][batch_idx]  # List[List[int]]

            if len(history_texts) != len(history_speeches):
                msg = (
                    f"[History mismatch] sample={batch_idx} "
                    f"text_turns={len(history_texts)} speech_turns={len(history_speeches)}"
                )
                logging.error(msg)

                if torch.distributed.is_initialized():
                    try:
                        torch.distributed.barrier()
                    except Exception:
                        pass

                raise AssertionError(msg)

            for hist_text, hist_speech in zip(history_texts, history_speeches):
                # A past turn with a transcript is a user turn; assistant turns have none.
                role = "user" if len(hist_text) > 0 else "assistant"
                ctx_parts.append(self.history_turn_embeddings(role, hist_text, hist_speech, device))

            ctx_emb = torch.cat(ctx_parts, dim=0)
            text_emb_list.append(ctx_emb)
            text_len_list.append(ctx_emb.size(0))

        text_emb = pad_sequence(text_emb_list, batch_first=True, padding_value=0.0)
        text_len = torch.tensor(text_len_list, dtype=torch.int32, device=device)

        speech_emb = self.speech_embedding(batch["speech_token"].to(device))

        lm_input, lm_target, lm_len, text_mask, interrupt_labels_seq, empty_text_mask = self.prepare_text_first(
            sos_emb,
            text_emb,
            text_len,
            batch["user_text_token"].to(device),
            batch["user_text_token_len"].to(device),
            batch["speech_token"].to(device),
            speech_emb,
            batch["speech_token_len"].to(device),
            batch.get("interrupt_labels", None).to(device) if "interrupt_labels" in batch else None,
        )

        lm_input, lm_target, lm_len, text_mask, interrupt_labels_seq = self._truncate_lm_inputs(
            lm_input,
            lm_target,
            lm_len,
            text_mask,
            interrupt_labels_seq,
        )

        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            batch_size = lm_input.size(0)
            max_seq_len = lm_input.size(1)
            avg_seq_len = lm_len.float().mean().item()
            logging.info(f"[TOD LLM] Batch size: {batch_size}, Max seq len: {max_seq_len}, Avg seq len: {avg_seq_len:.1f}")
            logging.info(f"[TOD LLM] Context lengths - min: {text_len.min().item()}, max: {text_len.max().item()}, avg: {text_len.float().mean().item():.1f}")

        hidden, _ = self.llm(lm_input, lm_len)

        # TEXT / SPEECH losses — only compute each head on its relevant positions
        # to avoid materializing huge intermediate tensors (especially lm_head with ~152k vocab)
        text_positions = text_mask & (lm_target != IGNORE_ID)
        speech_positions = (~text_mask) & (lm_target != IGNORE_ID)

        n_text = text_positions.sum().clamp(min=1)
        n_speech = speech_positions.sum().clamp(min=1)

        if text_positions.any():
            text_hidden = hidden[text_positions]                         # (N_text, D)
            text_logits = self.llm.model.lm_head(text_hidden)           # (N_text, text_vocab)
            loss_text_sum = self.text_loss(text_logits, lm_target[text_positions])
        else:
            loss_text_sum = torch.tensor(0.0, device=hidden.device)

        if speech_positions.any():
            speech_hidden = hidden[speech_positions]                     # (N_speech, D)
            speech_logits = self.llm_decoder(speech_hidden)             # (N_speech, speech_vocab)
            loss_speech_sum = self.speech_loss(speech_logits, lm_target[speech_positions])
        else:
            loss_speech_sum = torch.tensor(0.0, device=hidden.device)

        if self.loss_weighting_method == "token_weighted":
            # Token-weighted: proper AR LM objective
            # Speech tokens naturally contribute more when there are more of them
            # Alpha > 1.0 further boosts speech contribution
            alpha = self.speech_alpha
            loss = (loss_text_sum + alpha * loss_speech_sum) / (n_text + alpha * n_speech)
            weight_text = torch.tensor(1.0)
            weight_speech = torch.tensor(alpha)

        elif self.loss_weighting_method == "uncertainty":
            # Uncertainty weighting: precision * loss + log_var (regularization)
            # Normalize to per-token losses first for comparable scales
            loss_text_mean = loss_text_sum / n_text
            loss_speech_mean = loss_speech_sum / n_speech

            precision_text = torch.exp(-self.log_var_text)
            precision_speech = torch.exp(-self.log_var_speech)
            loss = precision_text * loss_text_mean + self.log_var_text + precision_speech * loss_speech_mean + self.log_var_speech
            weight_text = precision_text.detach()
            weight_speech = precision_speech.detach()

        loss_text = loss_text_sum / n_text
        loss_speech = loss_speech_sum / n_speech

        acc_interrupt = torch.tensor(float("nan"), device=loss.device)
        acc_interrupt_listen = torch.tensor(float("nan"), device=loss.device)
        acc_interrupt_finished = torch.tensor(float("nan"), device=loss.device)
        acc_interrupt_bargein = torch.tensor(float("nan"), device=loss.device)
        if interrupt_labels_seq is not None:
            # Skip interrupt loss if all labels are IGNORE_ID to avoid NaN
            if (interrupt_labels_seq != IGNORE_ID).any():
                ilogits = self.interrupt_head(hidden)
                iloss = self.interrupt_loss(ilogits.reshape(-1, 3), interrupt_labels_seq.reshape(-1))
                loss = loss + self.interrupt_weight * iloss
                acc_interrupt = th_accuracy(
                    ilogits.reshape(-1, 3),
                    interrupt_labels_seq,
                    IGNORE_ID,
                )
                # Per-class accuracy (0=listen, 1=finished, 2=bargein)
                with torch.no_grad():
                    ipreds = ilogits.argmax(dim=-1)
                    valid_mask = interrupt_labels_seq != IGNORE_ID
                    if valid_mask.any():
                        labels_valid = interrupt_labels_seq[valid_mask]
                        preds_valid = ipreds[valid_mask]
                        listen_mask = labels_valid == 0
                        finished_mask = labels_valid == 1
                        bargein_mask = labels_valid == 2
                        if listen_mask.any():
                            acc_interrupt_listen = (preds_valid[listen_mask] == 0).float().mean().detach()
                        if finished_mask.any():
                            acc_interrupt_finished = (preds_valid[finished_mask] == 1).float().mean().detach()
                        if bargein_mask.any():
                            acc_interrupt_bargein = (preds_valid[bargein_mask] == 2).float().mean().detach()

        with torch.no_grad():
            if text_positions.any():
                text_preds = text_logits.argmax(dim=-1)
                text_tgt = lm_target[text_positions]
                acc_text = (text_preds == text_tgt).float().mean()
            else:
                acc_text = torch.tensor(0.0)

            if speech_positions.any():
                speech_preds = speech_logits.argmax(dim=-1)
                speech_tgt = lm_target[speech_positions]
                acc_speech = (speech_preds == speech_tgt).float().mean()
            else:
                acc_speech = torch.tensor(0.0)

            # Split accuracies by empty transcript vs normal transcript (user turns only).
            # empty_text_mask values: -1=assistant turn, 0=full text user turn, 1=empty text user turn
            empty_expanded = empty_text_mask.reshape(-1, 1).expand_as(text_mask)

            text_pos_empty = text_positions & (empty_expanded == 1)
            speech_pos_empty = speech_positions & (empty_expanded == 1)
            text_pos_full = text_positions & (empty_expanded == 0)
            speech_pos_full = speech_positions & (empty_expanded == 0)

            if text_pos_empty.any():
                h = hidden[text_pos_empty]
                p = self.llm.model.lm_head(h).argmax(dim=-1)
                acc_text_empty = (p == lm_target[text_pos_empty]).float().mean()
            else:
                acc_text_empty = torch.tensor(0.0)

            if text_pos_full.any():
                h = hidden[text_pos_full]
                p = self.llm.model.lm_head(h).argmax(dim=-1)
                acc_text_full = (p == lm_target[text_pos_full]).float().mean()
            else:
                acc_text_full = torch.tensor(0.0)

            if speech_pos_empty.any():
                h = hidden[speech_pos_empty]
                p = self.llm_decoder(h).argmax(dim=-1)
                acc_speech_empty = (p == lm_target[speech_pos_empty]).float().mean()
            else:
                acc_speech_empty = torch.tensor(0.0)

            if speech_pos_full.any():
                h = hidden[speech_pos_full]
                p = self.llm_decoder(h).argmax(dim=-1)
                acc_speech_full = (p == lm_target[speech_pos_full]).float().mean()
            else:
                acc_speech_full = torch.tensor(0.0)

        return {
            "loss": loss,  # Keep as tensor for backward()
            "loss_text": loss_text.item() if torch.is_tensor(loss_text) else loss_text,
            "loss_speech": loss_speech.item() if torch.is_tensor(loss_speech) else loss_speech,
            "acc_text": acc_text.item() if torch.is_tensor(acc_text) else acc_text,
            "acc_speech": acc_speech.item() if torch.is_tensor(acc_speech) else acc_speech,
            "acc_interrupt": acc_interrupt.item() if torch.is_tensor(acc_interrupt) else acc_interrupt,
            "acc_interrupt_listen": acc_interrupt_listen.item() if torch.is_tensor(acc_interrupt_listen) else acc_interrupt_listen,
            "acc_interrupt_finished": acc_interrupt_finished.item() if torch.is_tensor(acc_interrupt_finished) else acc_interrupt_finished,
            "acc_interrupt_bargein": acc_interrupt_bargein.item() if torch.is_tensor(acc_interrupt_bargein) else acc_interrupt_bargein,
            "acc_text_empty": acc_text_empty.item() if torch.is_tensor(acc_text_empty) else acc_text_empty,
            "acc_text_full": acc_text_full.item() if torch.is_tensor(acc_text_full) else acc_text_full,
            "acc_speech_empty": acc_speech_empty.item() if torch.is_tensor(acc_speech_empty) else acc_speech_empty,
            "acc_speech_full": acc_speech_full.item() if torch.is_tensor(acc_speech_full) else acc_speech_full,
            "weight_text": weight_text.item() if torch.is_tensor(weight_text) else weight_text,
            "weight_speech": weight_speech.item() if torch.is_tensor(weight_speech) else weight_speech,
            "n_text": n_text.item() if torch.is_tensor(n_text) else n_text,
            "n_speech": n_speech.item() if torch.is_tensor(n_speech) else n_speech
        }

    @torch.inference_mode()
    def stream_interrupt(
        self,
        text: torch.Tensor,
        assistant_speech_tokens: Iterable,
        history_turns: Optional[List[Dict]] = None,
    ):
        """Listening Mode: turn-taking probabilities for an incoming assistant turn.

        The assistant's speech tokens are read one at a time, as they arrive,
        after the text context (1, L) and the past turns. For each token yields
        a (3,) tensor: the probabilities of listen, turn-end and barge-in.
        """
        device = text.device
        embed_text = self.llm.model.model.embed_tokens
        parts = [self.speech_embedding.weight[self.sos].unsqueeze(0), embed_text(text).squeeze(0)]
        for turn in history_turns or []:
            text_token = turn.get("text_token", [])
            if isinstance(text_token, torch.Tensor):
                text_token = text_token.tolist()
            parts.append(self.history_turn_embeddings(
                turn.get("role", "assistant"), text_token, turn["speech_token"], device))
        parts.append(embed_text(torch.tensor(
            [self.text_im_start, self.text_role_assistant, self.text_begin_of_audio], device=device)))
        step_input = torch.cat(parts, dim=0).unsqueeze(0)

        cache = None
        for token in assistant_speech_tokens:
            token = torch.as_tensor(token, dtype=torch.long, device=device)
            step_input = torch.cat([step_input, self.speech_embedding(token).reshape(1, 1, -1)], dim=1)
            seq_len = step_input.shape[1] if cache is None else step_input.shape[1] + cache[0][0].size(2)
            masks = torch.tril(torch.ones((1, seq_len, seq_len), device=device)).bool()
            hidden, cache = self.llm.forward_one_step(step_input, masks=masks, cache=cache)
            yield torch.softmax(self.interrupt_head(hidden[:, -1]).float(), dim=-1)[0]
            step_input = step_input[:, :0]

    def inference_interrupt(
        self,
        text: torch.Tensor,
        assistant_speech_token: torch.Tensor,
        history_turns: Optional[List[Dict]] = None,
    ) -> torch.Tensor:
        """Turn-taking probabilities of a whole assistant turn (1, T): a (T, 3) tensor."""
        probs = list(self.stream_interrupt(text, assistant_speech_token.flatten(), history_turns))
        return torch.stack(probs) if probs else torch.zeros(0, 3, device=text.device)

    @torch.inference_mode()
    def inference_text_first(
        self,
        text: torch.Tensor,
        text_len: torch.Tensor,
        prompt_text: torch.Tensor,
        prompt_text_len: torch.Tensor,
        prompt_speech_token: torch.Tensor,
        prompt_speech_token_len: torch.Tensor,
        embedding: torch.Tensor,
        uuid: str = "",
        history_speech_token: Optional[torch.Tensor] = None,
        history_speech_token_len: Optional[torch.Tensor] = None,
        history_turns: Optional[List[Dict]] = None,
        sampling: int = 25,
        max_text_len: int = 256,
        max_speech_len: int = 1024,
        skip_text: bool = False,
    ):
        """
        Text-first inference: generate text tokens then speech tokens.
        Yields tuples of (mode, token_id), where mode is 'text' or 'speech'.
        """
        device = text.device

        sos_emb = self.speech_embedding.weight[self.sos].unsqueeze(0)
        if prompt_text is not None and prompt_text_len is not None and prompt_text_len.item() > 0:
            text = torch.cat([prompt_text, text], dim=1)
        text_emb = self.llm.model.model.embed_tokens(text).squeeze(0)

        ctx_parts = [sos_emb, text_emb]

        # The dialogue so far, turn by turn
        if history_turns:
            for turn in history_turns:
                speech_token = turn.get("speech_token")
                if speech_token is None:
                    continue
                text_token = turn.get("text_token", [])
                if isinstance(text_token, torch.Tensor):
                    text_token = text_token.tolist()
                ctx_parts.append(self.history_turn_embeddings(
                    turn.get("role", "assistant"), text_token, speech_token, device))
        # Without per-turn history: one block of speech tokens, as an assistant turn
        elif history_speech_token is not None and history_speech_token.numel() > 0:
            ctx_parts.append(self.history_turn_embeddings("assistant", [], history_speech_token, device))

        # Current user turn prefix: <|im_start|><|role_user|><|begin_of_transcript|>
        im_start_emb = self.llm.model.model.embed_tokens(
            torch.tensor([[self.text_im_start]], device=device)
        ).squeeze(0)
        role_user_emb = self.llm.model.model.embed_tokens(
            torch.tensor([[self.text_role_user]], device=device)
        ).squeeze(0)
        bot_emb = self.llm.model.model.embed_tokens(
            torch.tensor([[self.text_begin_of_transcript]], device=device)
        ).squeeze(0)
        ctx_parts.extend([im_start_emb, role_user_emb, bot_emb])

        lm_input = torch.cat(ctx_parts, dim=0).unsqueeze(0)

        def step_forward(step_input, cache):
            seq_len = step_input.shape[1] if cache is None else step_input.shape[1] + cache[0][0].size(2)
            masks = torch.tril(torch.ones((1, seq_len, seq_len), device=device)).bool()
            hidden, cache = self.llm.forward_one_step(step_input, masks=masks, cache=cache)
            return hidden, cache

        cache = None
        hidden, cache = step_forward(lm_input, cache)

        if not skip_text:
            decoded_text = []
            for _ in range(max_text_len):
                text_logits = self.llm.model.lm_head(hidden[:, -1])
                next_id = self.sample_text_token(text_logits.squeeze(0), decoded_text, sampling)
                if next_id == self.text_end_of_transcript:
                    break
                decoded_text.append(next_id)
                yield "text", next_id
                next_emb = self.llm.model.model.embed_tokens(
                    torch.tensor([[next_id]], device=device)
                )
                hidden, cache = step_forward(next_emb, cache)

        eot_emb = self.llm.model.model.embed_tokens(
            torch.tensor([[self.text_end_of_transcript]], device=device)
        )
        hidden, cache = step_forward(eot_emb, cache)
        boa_emb = self.llm.model.model.embed_tokens(
            torch.tensor([[self.text_begin_of_audio]], device=device)
        )
        hidden, cache = step_forward(boa_emb, cache)

        decoded_speech = []
        for _ in range(max_speech_len):
            speech_logits = self.llm_decoder(hidden[:, -1])
            next_id = self.sampling(speech_logits.squeeze(0), decoded_speech, sampling)
            if next_id == self.end_of_audio:
                break
            decoded_speech.append(next_id)
            yield "speech", next_id
            next_emb = self.speech_embedding.weight[next_id].reshape(1, 1, -1)
            hidden, cache = step_forward(next_emb, cache)
