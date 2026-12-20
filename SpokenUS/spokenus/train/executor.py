"""The Stage 2 training loop over one epoch.

Derived from the CosyVoice executor (Apache License 2.0,
Copyright (c) 2020 Mobvoi Inc, 2024 Alibaba Inc), reduced to language-model training.
"""
import logging
import math
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
from tqdm import tqdm

from spokenus.train.utils import (
    batch_backward, batch_forward, cosyvoice_join, log_per_save, log_per_step, save_model,
    update_parameter_and_lr,
)

SPEECH_HEADS = ('speech_embedding', 'llm_decoder', 'interrupt_head')


class Executor:
    def __init__(self):
        self.step = 0
        self.epoch = 0
        self.rank = int(os.environ.get('RANK', 0))
        self.wandb = None

    def _log_wandb_losses(self, info_dict, prefix):
        if self.wandb is None:
            return
        log_data = {
            "epoch": self.epoch,
            "step": self.step,
            "lr": info_dict.get("lr", None),
            "grad_norm": info_dict.get("grad_norm", None),
        }
        for key, value in info_dict.get("loss_dict", {}).items():
            if torch.isfinite(torch.as_tensor(value)):
                log_data[f"{prefix}/{key}"] = value
        self.wandb.log(log_data, step=self.step)

    def _freeze_backbone(self, model):
        """Freeze the language model backbone; the speech heads stay trainable."""
        m = model.module if hasattr(model, 'module') else model
        frozen = 0
        for name, param in m.named_parameters():
            if any(head in name for head in SPEECH_HEADS):
                continue
            param.requires_grad = False
            frozen += 1
        if self.rank == 0:
            logging.info(f'Backbone frozen: {frozen} params frozen, speech heads trainable')

    def _unfreeze_backbone(self, model):
        m = model.module if hasattr(model, 'module') else model
        unfrozen = 0
        for _, param in m.named_parameters():
            if not param.requires_grad:
                param.requires_grad = True
                unfrozen += 1
        if self.rank == 0:
            logging.info(f'Backbone unfrozen at step {self.step}: {unfrozen} params unfrozen')

    def discard_leftover_gradients(self, optimizer):
        """An epoch whose number of batches is not a multiple of accum_grad ends
        with gradients that were never applied. They are dropped, so that they
        are not added to the first update of the next epoch."""
        optimizer.zero_grad()

    def reached_max_steps(self, info_dict):
        max_steps = info_dict.get('max_steps')
        return max_steps is not None and self.step >= int(max_steps)

    def train_one_epoc(self, model, optimizer, scheduler, train_data_loader, cv_data_loader, writer, info_dict, scaler, group_join):
        self.discard_leftover_gradients(optimizer)
        step_at_start = self.step
        lr = optimizer.param_groups[0]['lr']
        logging.info('Epoch {} TRAIN info lr {} rank {}'.format(self.epoch, lr, self.rank))
        logging.info('using accumulate grad, new batch size is {} times'
                     ' larger than before'.format(info_dict['accum_grad']))
        model.train()
        # model.join lets DDP train with uneven numbers of batches across processes.
        with model.join():
            try:
                total_batches = len(train_data_loader)
            except TypeError:
                total_batches = None
            pbar = tqdm(
                disable=self.rank != 0,
                desc=f"train epoch {self.epoch}",
                unit="batch",
                total=total_batches,
            )

            # Optional warm-up of the speech heads with the backbone frozen.
            backbone_freeze_steps = int(info_dict.get('backbone_freeze_steps', 0))
            backbone_frozen = backbone_freeze_steps > 0 and self.step < backbone_freeze_steps
            if backbone_frozen:
                self._freeze_backbone(model)

            for batch_idx, batch_dict in enumerate(train_data_loader):
                pbar.update(1)
                info_dict["tag"] = "TRAIN"
                info_dict["step"] = self.step
                info_dict["epoch"] = self.epoch
                info_dict["batch_idx"] = batch_idx
                if cosyvoice_join(group_join, info_dict):
                    break

                if backbone_frozen and self.step >= backbone_freeze_steps:
                    self._unfreeze_backbone(model)
                    backbone_frozen = False

                # Between optimiser steps, gradients accumulate locally without
                # being synchronised across processes.
                at_update = (batch_idx + 1) % info_dict["accum_grad"] == 0
                context = nullcontext if at_update else model.no_sync
                with context():
                    info_dict["batch"] = batch_dict
                    info_dict = batch_forward(model, batch_dict, scaler, info_dict)
                    info_dict = batch_backward(model, scaler, info_dict)

                info_dict = update_parameter_and_lr(model, optimizer, scheduler, scaler, info_dict)
                log_per_step(writer, info_dict)
                self._log_wandb_losses(info_dict, "train")
                if at_update:
                    self.step += 1
                    info_dict["step"] = self.step
                    at_limit = self.reached_max_steps(info_dict)
                    if at_limit or (info_dict['save_per_step'] > 0 and self.step % info_dict['save_per_step'] == 0):
                        if info_dict.get('do_cv', True):
                            dist.barrier()
                            self.cv(model, cv_data_loader, writer, info_dict, on_batch_end=False)
                            model.train()
                        else:
                            log_per_save(writer, info_dict)
                            save_model(model, 'epoch_{}_step_{}'.format(self.epoch, self.step), info_dict)
                    if at_limit:
                        break
            pbar.close()
        if info_dict.get('max_steps') is not None and self.step == step_at_start:
            # Training by step count would otherwise repeat such epochs forever.
            raise RuntimeError(
                'Epoch {} ended without an optimiser update: it had fewer than accum_grad ({}) batches'.format(
                    self.epoch, info_dict['accum_grad']))
        if self.reached_max_steps(info_dict):
            return
        if info_dict.get('do_cv', True):
            dist.barrier()
            self.cv(model, cv_data_loader, writer, info_dict, on_batch_end=True)
        else:
            # Save at least once per epoch when validation is off.
            log_per_save(writer, info_dict)
            save_model(model, 'epoch_{}_whole'.format(self.epoch), info_dict)

    @torch.inference_mode()
    def cv(self, model, cv_data_loader, writer, info_dict, on_batch_end=True):
        """Validation: average the losses over the validation batches, then save."""
        logging.info('Epoch {} Step {} on_batch_end {} CV rank {}'.format(self.epoch, self.step, on_batch_end, self.rank))
        model.eval()
        max_batches = int(info_dict.get('cv_max_batches', -1))
        sums, counts = {}, {}
        for batch_idx, batch_dict in enumerate(cv_data_loader):
            if max_batches > 0 and batch_idx >= max_batches:
                break
            info_dict["tag"] = "CV"
            info_dict["step"] = self.step
            info_dict["epoch"] = self.epoch
            info_dict["batch_idx"] = batch_idx

            num_utts = len(batch_dict["utts"])

            info_dict = batch_forward(model, batch_dict, None, info_dict)

            # An accuracy of a class absent from the batch is NaN and is left out.
            for k, v in info_dict['loss_dict'].items():
                val = v.item() if torch.is_tensor(v) else v
                if math.isnan(val):
                    continue
                sums[k] = sums.get(k, 0.0) + val * num_utts
                counts[k] = counts.get(k, 0) + num_utts
            log_per_step(None, info_dict)
        info_dict['loss_dict'] = {k: sums[k] / counts[k] for k in sums}
        log_per_save(writer, info_dict)
        self._log_wandb_losses(info_dict, "cv")
        model_name = 'epoch_{}_whole'.format(self.epoch) if on_batch_end else 'epoch_{}_step_{}'.format(self.epoch, self.step)
        save_model(model, model_name, info_dict)
