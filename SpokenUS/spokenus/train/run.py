# Derived from CosyVoice (https://github.com/FunAudioLLM/CosyVoice),
# Apache License 2.0, Copyright (c) 2024 Alibaba Inc. Modified for SpokenUS.
import argparse
import datetime
import itertools
import logging
import os
import warnings
from copy import deepcopy

import torch
import torch.distributed as dist
from hyperpyyaml import load_hyperpyyaml
from torch.distributed.elastic.multiprocessing.errors import record

from spokenus.settings import require_path
from spokenus.train.executor import Executor
from spokenus.train.utils import (
    init_dataset_and_dataloader, init_distributed, init_optimizer_and_scheduler, init_summarywriter,
    load_checkpoint_for_resume, save_model, wrap_cuda_model,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
for noisy in ["urllib3", "requests", "asyncio", "torchaudio", "torch.distributed", "triton"]:
    logging.getLogger(noisy).setLevel(logging.ERROR)


def get_args(argv=None):
    parser = argparse.ArgumentParser(description='Stage 2 training of SpokenUS')
    parser.add_argument('--config', required=True, help='config file')
    parser.add_argument('--train_data', required=True, help='list of training parquet files')
    parser.add_argument('--cv_data', required=True, help='list of validation parquet files')
    parser.add_argument('--stage1_dir', help='Stage 1 model and tokenizer folder (default: SPOKENUS_STAGE1_DIR)')
    parser.add_argument('--checkpoint', help='checkpoint to resume from')
    parser.add_argument('--model_dir', required=True, help='folder to save checkpoints in')
    parser.add_argument('--tensorboard_dir', default='tensorboard', help='tensorboard log dir')
    parser.add_argument('--ddp.dist_backend', dest='dist_backend', default='nccl', choices=['nccl', 'gloo'],
                        help='distributed backend')
    parser.add_argument('--num_workers', default=0, type=int, help='number of data loading workers')
    parser.add_argument('--prefetch', default=100, type=int, help='batches prefetched per worker')
    parser.add_argument('--pin_memory', action='store_true', default=False, help='use pinned memory for loading')
    parser.add_argument('--use_amp', action='store_true', default=False, help='train in bf16 mixed precision')
    parser.add_argument('--timeout', default=60, type=int, help='seconds to wait for the other processes at each batch')
    parser.add_argument('--use_wandb', action='store_true', default=False, help='log to Weights & Biases')
    parser.add_argument('--wandb_project', default='spokenus', help='wandb project name')
    parser.add_argument('--wandb_run_name', default=None, help='wandb run name')
    return parser.parse_args(argv)


@record
def main():
    args = get_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    stage1_dir = args.stage1_dir or str(require_path("SPOKENUS_STAGE1_DIR"))
    with open(args.config, 'r') as f:
        configs = load_hyperpyyaml(f, overrides={'stage1_dir': stage1_dir})

    wandb = None
    if args.use_wandb and int(os.environ.get("RANK", "0")) == 0:
        import wandb
        run_name = args.wandb_run_name
        if run_name is None:
            run_name = f"{configs['train_conf'].get('tag', 'run')}-{datetime.datetime.now().strftime('%m%d-%H%M')}"
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=configs,
            dir=args.model_dir,
            resume="allow",
            settings=wandb.Settings(console="off", start_method="thread"),
        )

    configs['train_conf'].update(vars(args))
    configs['train_conf']['stage1_dir'] = stage1_dir
    configs['train_conf']['dtype'] = 'bf16' if args.use_amp else 'fp32'

    init_distributed(args)
    train_dataset, cv_dataset, train_data_loader, cv_data_loader = init_dataset_and_dataloader(args, configs)
    writer = init_summarywriter(args)

    model = configs['llm']
    start_step, start_epoch = 0, -1
    if args.checkpoint is not None:
        logging.info('Loading checkpoint {}'.format(args.checkpoint))
        start_step, start_epoch = load_checkpoint_for_resume(model, args.checkpoint)

    model = wrap_cuda_model(model)
    optimizer, scheduler = init_optimizer_and_scheduler(configs, model)
    scheduler.set_step(start_step)

    info_dict = deepcopy(configs['train_conf'])
    info_dict['step'] = start_step
    info_dict['epoch'] = start_epoch
    save_model(model, 'init', info_dict)

    executor = Executor()
    executor.step = start_step
    executor.wandb = wandb

    scaler = torch.amp.GradScaler('cuda') if args.use_amp else None
    print('start step {} start epoch {}'.format(start_step, start_epoch))

    max_epoch = info_dict.get('max_epoch')
    if max_epoch is None and info_dict.get('max_steps') is None:
        raise ValueError("train_conf needs max_steps or max_epoch")
    epochs = itertools.count(start_epoch + 1) if max_epoch is None else range(start_epoch + 1, max_epoch)
    for epoch in epochs:
        if executor.reached_max_steps(info_dict):
            break
        executor.epoch = epoch
        info_dict['epoch'] = epoch
        train_dataset.set_epoch(epoch)
        dist.barrier()
        group_join = dist.new_group(backend="gloo", timeout=datetime.timedelta(seconds=args.timeout))
        executor.train_one_epoc(model, optimizer, scheduler, train_data_loader, cv_data_loader, writer, info_dict, scaler, group_join)
        dist.destroy_process_group(group_join)


if __name__ == '__main__':
    main()
