"""Building blocks of Stage 2 training: data loading, optimiser, one step, checkpoints.

Derived from the CosyVoice training utilities (Apache License 2.0,
Copyright (c) 2019 Mobvoi Inc, 2023 Horizon Inc, 2024 Alibaba Inc), reduced
to the language-model path with PyTorch DDP.
"""
import datetime
import logging
import os
import re

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.optim as optim
import yaml
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from spokenus.model.tod_model import load_state_strict
from spokenus.vendor.cosyvoice.dataset.dataset import Dataset
from spokenus.vendor.cosyvoice.utils.file_utils import read_lists
from spokenus.vendor.cosyvoice.utils.scheduler import NoamHoldAnnealing, WarmupLR

try:   # optional: only needed with --use_wandb
    import wandb
except ImportError:
    wandb = None

class ConstantWarmupLR(torch.optim.lr_scheduler.LRScheduler):
    """Linear warm-up over `warmup_steps` updates, then a constant learning rate."""

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int = 0):
        self.warmup_steps = warmup_steps
        super().__init__(optimizer)

    def get_lr(self):
        scale = min(1.0, self.last_epoch / self.warmup_steps) if self.warmup_steps > 0 else 1.0
        return [lr * scale for lr in self.base_lrs]

    def set_step(self, step: int):
        self.last_epoch = step
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group['lr'] = lr


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def init_distributed(args):
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ.get('RANK', 0))
    logging.info('training on multiple gpus, this gpu {}'.format(local_rank) +
                 ', rank {}, world_size {}'.format(rank, world_size))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(args.dist_backend)
    return world_size, local_rank, rank


def init_dataset_and_dataloader(args, configs):
    for list_file in (args.train_data, args.cv_data):
        shards = [path for path in read_lists(list_file) if path]
        missing = [path for path in shards if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(f'{list_file} lists files that do not exist: {", ".join(missing)}')
        for path in shards:
            try:
                pq.ParquetFile(path).metadata
            except Exception as error:
                raise RuntimeError(f'{list_file} lists a shard that cannot be read: {path}: {error}') from error
    data_pipeline = configs['data_pipeline']
    train_dataset = Dataset(args.train_data, data_pipeline=data_pipeline, mode='train', shuffle=True, partition=True)
    cv_dataset = Dataset(args.cv_data, data_pipeline=data_pipeline, mode='train', shuffle=False, partition=False)
    # prefetch_factor is only valid with worker processes
    loading = dict(batch_size=None, pin_memory=args.pin_memory, num_workers=args.num_workers)
    if args.num_workers > 0:
        loading['prefetch_factor'] = args.prefetch
    train_data_loader = DataLoader(train_dataset, **loading)
    cv_data_loader = DataLoader(cv_dataset, **loading)
    return train_dataset, cv_dataset, train_data_loader, cv_data_loader


def wrap_cuda_model(model):
    assert torch.cuda.is_available(), 'Stage 2 training needs a GPU'
    model.cuda()
    # Allow unused params: the turn-taking head gets no gradient in a batch
    # without assistant turns.
    return torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)


def init_optimizer_and_scheduler(configs, model):
    train_conf = configs['train_conf']
    # Two parameter groups, so that the speech embedding and speech head (new,
    # randomly initialised) can take a different learning rate from the backbone.
    llm_params = []
    speech_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'speech_embedding' in name or 'llm_decoder' in name:
            speech_params.append(param)
        else:
            llm_params.append(param)

    base_lr = train_conf['optim_conf']['lr']
    speech_lr_multiplier = train_conf.get('speech_lr_multiplier', 1)
    param_groups = [
        {'params': llm_params, 'name': 'llm'},
        {'params': speech_params, 'lr': base_lr * speech_lr_multiplier, 'name': 'speech'}
    ]
    optim_conf = {k: v for k, v in train_conf['optim_conf'].items() if k != 'lr'}
    optim_conf['lr'] = base_lr

    if train_conf['optim'] == 'adam':
        optimizer = optim.Adam(param_groups, **optim_conf)
    elif train_conf['optim'] == 'adamw':
        optimizer = optim.AdamW(param_groups, **optim_conf)
    else:
        raise ValueError(f"unknown optimizer: {train_conf['optim']}")

    if train_conf['scheduler'] == 'warmuplr':
        scheduler = WarmupLR(optimizer, **train_conf['scheduler_conf'])
    elif train_conf['scheduler'] == 'NoamHoldAnnealing':
        scheduler = NoamHoldAnnealing(optimizer, **train_conf['scheduler_conf'])
    elif train_conf['scheduler'] == 'constantlr':
        scheduler = ConstantWarmupLR(optimizer, **train_conf['scheduler_conf'])
    else:
        raise ValueError(f"unknown scheduler: {train_conf['scheduler']}")
    return optimizer, scheduler


def init_summarywriter(args):
    writer = None
    if int(os.environ.get('RANK', 0)) == 0:
        from torch.utils.tensorboard import SummaryWriter
        os.makedirs(args.model_dir, exist_ok=True)
        writer = SummaryWriter(args.tensorboard_dir)
    return writer


def _plain(value):
    """Turn tensors into numbers so that the checkpoint record is plain YAML."""
    if torch.is_tensor(value):
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def save_checkpoint(model, path: str, info: dict) -> None:
    """Save weights with the `epoch` and `step` counters to `path`, and the run
    information to the `.yaml` beside it. The current batch is not recorded."""
    module = model.module if hasattr(model, 'module') else model
    torch.save({**module.state_dict(), 'epoch': info['epoch'], 'step': info['step']}, path)
    record = _plain({key: value for key, value in info.items() if key != 'batch'})
    record['save_time'] = datetime.datetime.now().strftime('%d/%m/%Y %H:%M:%S')
    with open(re.sub(r'\.pt$', '.yaml', path), 'w') as fout:
        yaml.safe_dump(record, fout)


def save_model(model, model_name, info_dict):
    if int(os.environ.get('RANK', 0)) != 0:
        return
    path = os.path.join(info_dict["model_dir"], '{}.pt'.format(model_name))
    save_checkpoint(model, path, info_dict)
    logging.info('Checkpoint: save to checkpoint {}'.format(path))


def load_checkpoint_for_resume(model, path: str):
    """Load a training checkpoint into `model`; return its (step, epoch).

    Every weight must be present with the right shape. Nothing is skipped.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    # Memory-mapped: the weights are copied into the model without first
    # holding a second full copy of the checkpoint in memory.
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    load_state_strict(model, state, f'model being resumed from {path}')
    return state.get('step', 0), state.get('epoch', -1)


def cosyvoice_join(group_join, info_dict):
    """True when another rank ran out of data, so this rank should stop the epoch."""
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ.get('RANK', 0))

    if info_dict["batch_idx"] == 0:
        return False
    try:
        timeout = None
        join_timeout = info_dict.get("timeout", None)
        if join_timeout is not None and join_timeout > 0:
            timeout = datetime.timedelta(seconds=join_timeout)
        if timeout is not None:
            dist.monitored_barrier(group=group_join, timeout=timeout)
        else:
            dist.monitored_barrier(group=group_join)
        return False
    except RuntimeError as e:
        logging.info("Detected uneven workload distribution: {}\n".format(e) +
                     "Break current worker to manually join all workers, " +
                     "world_size {}, current rank {}, current local_rank {}\n".
                     format(world_size, rank, local_rank))
        return True


def batch_forward(model, batch, scaler, info_dict, device=None):
    if device is None:
        device = int(os.environ.get('LOCAL_RANK', 0))
    autocast = torch.amp.autocast('cuda', enabled=scaler is not None, dtype=DTYPES[info_dict["dtype"]])
    with autocast:
        info_dict['loss_dict'] = model(batch, device)
    return info_dict


def batch_backward(model, scaler, info_dict):
    # The gradient is scaled for accumulation; the recorded loss stays the loss itself.
    scaled_loss = info_dict['loss_dict']['loss'] / info_dict['accum_grad']
    if scaler is not None:
        scaler.scale(scaled_loss).backward()
    else:
        scaled_loss.backward()
    info_dict['loss_dict']['loss'] = info_dict['loss_dict']['loss'].detach()
    return info_dict


def update_parameter_and_lr(model, optimizer, scheduler, scaler, info_dict):
    grad_norm = info_dict.get("grad_norm", 0.0)
    if (info_dict['batch_idx'] + 1) % info_dict["accum_grad"] == 0:
        if scaler is not None:
            scaler.unscale_(optimizer)
            grad_norm = clip_grad_norm_(model.parameters(), info_dict['grad_clip'])
            # With an infinite or NaN gradient the optimiser step is skipped.
            if torch.isfinite(grad_norm):
                scaler.step(optimizer)
            else:
                logging.warning('get infinite grad_norm, check your code/data if it appears frequently')
            scaler.update()
        else:
            grad_norm = clip_grad_norm_(model.parameters(), info_dict['grad_clip'])
            if torch.isfinite(grad_norm):
                optimizer.step()
            else:
                logging.warning('get infinite grad_norm, check your code/data if it appears frequently')
        optimizer.zero_grad()
        scheduler.step()
    info_dict["lr"] = optimizer.param_groups[0]['lr']
    info_dict["grad_norm"] = grad_norm
    return info_dict


def _finite_losses(loss_dict, prefix):
    out = {}
    for k, v in loss_dict.items():
        if torch.isfinite(torch.as_tensor(v)):
            out[f"{prefix}/{k}"] = v.item() if isinstance(v, torch.Tensor) else v
    return out


def log_per_step(writer, info_dict):
    tag = info_dict["tag"]
    epoch = info_dict.get('epoch', 0)
    step = info_dict["step"]
    batch_idx = info_dict["batch_idx"]
    loss_dict = info_dict['loss_dict']
    rank = int(os.environ.get('RANK', 0))
    at_update = (batch_idx + 1) % info_dict['accum_grad'] == 0

    # only rank 0 writes to tensorboard
    if writer is not None and at_update:
        for k in ['epoch', 'lr', 'grad_norm']:
            val = info_dict[k]
            if val is None and k == 'grad_norm':
                val = 0.0
            writer.add_scalar('{}/{}'.format(tag, k), val, step + 1)
        for name, value in _finite_losses(loss_dict, tag).items():
            writer.add_scalar(name, value, step + 1)

    if (batch_idx + 1) % info_dict['log_interval'] == 0:
        log_str = '{} Epoch {} Step {} Batch {} '.format(tag, epoch, step, batch_idx + 1)
        for name, value in _finite_losses(loss_dict, tag).items():
            log_str += '{} {:.6f} '.format(name.split('/', 1)[1], value)
        if tag == "TRAIN":
            grad_norm = info_dict.get('grad_norm', 0.0)
            if grad_norm is None:
                grad_norm = 0.0
            log_str += 'lr {:.8f} grad_norm {:.6f}'.format(info_dict["lr"], grad_norm)
        if isinstance(info_dict.get("batch", None), dict):
            utts = info_dict["batch"].get("utts", None)
            if isinstance(utts, (list, tuple)) and len(utts) > 0:
                log_str += f' utt0 {utts[0]}'
        log_str += ' rank {}'.format(rank)
        logging.info(log_str)

    if wandb is not None and wandb.run is not None and rank == 0 and at_update:
        log_data = {"epoch": epoch, "lr": info_dict.get("lr", None), "grad_norm": info_dict.get("grad_norm", None)}
        log_data.update(_finite_losses(loss_dict, tag))
        wandb.log(log_data, step=step)


def log_per_save(writer, info_dict):
    tag = info_dict["tag"]
    epoch = info_dict["epoch"]
    step = info_dict["step"]
    loss_dict = info_dict["loss_dict"]
    lr = info_dict['lr']
    rank = int(os.environ.get('RANK', 0))
    logging.info(
        'Epoch {} Step {} CV info lr {} {} rank {}'.format(
            epoch, step, lr, rank, ' '.join(['{} {}'.format(k, v) for k, v in loss_dict.items()])))

    if writer is not None:
        for k in ['epoch', 'lr']:
            writer.add_scalar('{}/{}'.format(tag, k), info_dict[k], step)
        for name, value in _finite_losses(loss_dict, tag).items():
            writer.add_scalar(name, value, step)

    if wandb is not None and wandb.run is not None and rank == 0:
        log_data = {"epoch": epoch, "step": step, "lr": lr}
        log_data.update(_finite_losses(loss_dict, tag))
        wandb.log(log_data, step=step)
