"""Qwen3 Training Script

Multi-node, multi-GPU training script for Qwen3 models using FSDP (Fully Sharded Data Parallel).
Supports distributed training, checkpointing, and comprehensive monitoring.
"""

import os
import sys

sys.path.append("./onerec_llm/models")

import argparse
import collections
import contextlib
import datetime
import gc
import itertools
import json
import logging
import queue
import threading
import time
from functools import partial
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
from accelerate import init_empty_weights
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoConfig, AutoTokenizer

from onerec_llm.data.dataloaders import get_dataloader
from onerec_llm.losses import CrossEntropyLoss, ChunkedLossComputer
from onerec_llm.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from onerec_llm.training.activations import set_activation_checkpointing
from onerec_llm.training.checkpoint import (
    AppState,
    DistributedCheckpointer,
    load_hf_checkpoint,
)
from onerec_llm.training.common import set_default_dtype
from onerec_llm.training.gradients import (
    EmbeddingGradientMasker,
    clip_grad_by_value,
    clip_grad_norm,
    compute_fsdp_zero2_grad_norm,
)
from onerec_llm.training.distributed import (
    load_from_full_model_state_dict,
    shard_model,
)
from onerec_llm.training.lr_schedulers import get_scheduler
from onerec_llm.utils.common import (
    Timer,
    dist_reduce_dict,
    get_optimizer_grouped_parameters,
    print_rank_0,
    set_random_seed,
    to_cuda,
)
from onerec_llm.utils.ds_utils import format_dict_or_list, print_input_info
from onerec_llm.utils.mfu_stats import MFUStats
from onerec_llm.utils.time_tracker import TimeTracker
from onerec_llm.training.supplementary_tracker import create_supplementary_tracker

# Disable garbage collection for performance
gc.disable()

# Set CUDA memory allocation configuration
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Process group timeout (24 hours)
PROCESS_GROUP_TIMEOUT = datetime.timedelta(minutes=60 * 24)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TrainingMetrics:
    """Manages training metrics accumulation and statistics.
    
    This class tracks metrics in two ways:
    - Period metrics (period_*): Accumulated over a logging period (logging_per_step steps)
    - Total metrics (total_*): Accumulated over the entire training run
    """
    
    def __init__(self):
        self.reset_period_accumulators()
        # Total metrics accumulated over entire training
        self.total_num_tokens = 0
        self.total_num_samples = 0
        self.total_num_valid_tokens = 0
        self.total_data_source_tokens = collections.defaultdict(int)
        self.local_period_data_source_samples = collections.defaultdict(int)
    
    def reset_period_accumulators(self):
        """Reset accumulated metrics for the current logging period."""
        # Period metrics: accumulated over logging_per_step steps
        self.period_sum_loss = 0.0
        self.period_sum_itemic_token_loss = 0.0
        self.period_sum_text_token_loss = 0.0
        self.period_num_tokens = 0
        self.period_num_samples = 0
        self.period_num_valid_tokens = 0
        self.period_data_source_loss = collections.defaultdict(float)
        self.period_data_source_tokens = collections.defaultdict(int)
        self.period_valid_data_source_tokens = collections.defaultdict(int)
        # Track number of steps in current period for averaging
        self.period_num_steps = 0
    
    def update(self, num_tokens, num_samples, num_valid_tokens):
        """Update both period and total metrics."""
        # Update period metrics (for current logging period)
        self.period_num_tokens += num_tokens
        self.period_num_samples += num_samples
        self.period_num_valid_tokens += num_valid_tokens
        
        # Update total metrics (for entire training)
        self.total_num_tokens += num_tokens
        self.total_num_samples += num_samples
        self.total_num_valid_tokens += num_valid_tokens


class TensorBoardLogger:
    """Manages TensorBoard logging in a separate thread."""
    
    def __init__(self, tb_writer: Optional[SummaryWriter]):
        self.tb_writer = tb_writer
        self.metrics_queue = queue.Queue(maxsize=8)
        self.thread = None
        
        if tb_writer is not None and dist.get_rank() == 0:
            self.thread = threading.Thread(
                target=self._write_async,
                args=(tb_writer, self.metrics_queue),
                daemon=True
            )
            self.thread.start()
    
    def _write_async(self, tb_writer, metrics_queue):
        """Async TensorBoard writer thread."""
        while True:
            (global_step, log_dict, ticker_stats, ds_loss, ds_tokens,
             ds_samples, ds_valid_tokens) = metrics_queue.get()
            total_num_samples = log_dict["perf/total_num_samples"]
            total_num_valid_tokens = log_dict["perf/valid_total_num_tokens"]
            
            # Log main metrics
            for name, data in log_dict.items():
                if data is not None and tb_writer:
                    tb_writer.add_scalar(
                        name, data, global_step=global_step, new_style=True
                    )
                    
                    # Log training metrics by valid tokens
                    if name.startswith("training/"):
                        tb_writer.add_scalar(
                            f"x_token_{name}",
                            data,
                            global_step=total_num_valid_tokens,
                            new_style=True
                        )
            
            # Log ticker stats
            for name, data in ticker_stats.items():
                tb_writer.add_scalar(
                    f"ticker/{name}", data, global_step=global_step, new_style=True
                )
            
            # Log data source metrics (mean CE over supervised tokens only)
            if ds_loss and tb_writer:
                denom_map = ds_valid_tokens if ds_valid_tokens else ds_tokens
                for key, loss_sum in ds_loss.items():
                    tb_writer.add_scalar(
                        f"data_source_loss/{key}",
                        loss_sum / (denom_map.get(key, 0) + 1e-6),
                        global_step=global_step,
                        new_style=True
                    )
            
            if ds_samples and tb_writer:
                for key, samples in ds_samples.items():
                    tb_writer.add_scalar(
                        f"data_source_sample_ratio/{key}",
                        1.0 * samples / total_num_samples,
                        global_step=global_step,
                        new_style=True
                    )
                
                total_tokens = sum(ds_tokens.values())
                if total_tokens > 0:
                    for key, num_tokens in ds_tokens.items():
                        tb_writer.add_scalar(
                            f"data_source_token_ratio/{key}",
                            1.0 * num_tokens / total_tokens,
                            global_step=global_step,
                            new_style=True
                        )
    
    def log(self, global_step, log_dict, ticker_stats, ds_loss, ds_tokens, ds_samples,
            ds_valid_tokens=None):
        """Queue metrics for async logging.

        ds_tokens: all tokens per source (for token_ratio).
        ds_valid_tokens: loss_mask==1 tokens per source (for data_source_loss mean).
        """
        if self.tb_writer is not None:
            self.metrics_queue.put((
                global_step, log_dict, ticker_stats, ds_loss, ds_tokens, ds_samples,
                ds_valid_tokens or {},
            ))


def get_argument_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(description="Qwen3 Training Script")
    
    # Checkpoint arguments
    parser.add_argument("--model_dir", type=str, default=None,
                       help="Directory of the pretrained model")
    parser.add_argument("--resume_from", type=str, default=None,
                       help="Checkpoint directory to resume from")
    parser.add_argument("--resume_from_tag", type=str, default=None,
                       help="Checkpoint tag to resume from")
    parser.add_argument("--resume_training_state", action="store_true",
                       help="Whether to resume training state including optimizer, scheduler, and dataloader")
    parser.add_argument("--use_fp32_weight", action="store_true",
                       help="Use fp32 for model weight updating")
    parser.add_argument("--use_fp32_reduce", action="store_true",
                       help="Use fp32 for gradient reduction")
    parser.add_argument("--reshard_after_forward", action="store_true",
                       help="Enable reshard_after_forward to enable Zero3")
    parser.add_argument("--save_checkpoint_per_step", type=int, default=1000,
                       help="Number of steps to save a checkpoint")
    parser.add_argument("--save_at_steps_file", type=str, default=None,
                       help="JSON file with extra steps to save (e.g. day boundaries). "
                            "Format: {\"boundary_steps\": [1233, 2466, ...], \"labels\": [...]}")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="Directory to write the trained model")
    parser.add_argument("--model_class", type=str, default="Qwen3ForCausalLM",
                       help="Model class name")
    
    # Dataset arguments
    parser.add_argument("--dataset_config", type=str, default=None,
                       help="Path to dataset configuration JSON file")
    parser.add_argument("--max_length", type=int, default=None,
                       help="Max tokens per sentence")
    parser.add_argument("--minibatch_size", type=int, default=4096,
                       help="Minibatch size")
    parser.add_argument("--start_optimize_embedding_index", type=int, default=0,
                       help="Start optimize embedding index for finetuning")
    
    # Learning rate arguments
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine_with_min_lr",
                       help="Learning rate scheduler type")
    parser.add_argument("--num_warmup_steps", type=int, default=0,
                       help="Number of warmup steps")
    parser.add_argument("--num_training_steps", type=int, default=1000,
                       help="Number of training steps")
    parser.add_argument("--experiment_stop_after_steps", type=int, default=0,
                       help="Optional gate-only early stop while retaining the full LR schedule")
    parser.add_argument("--min_lr", type=float, default=1e-6,
                       help="Minimum learning rate after cosine schedule")
    
    # Optimizer arguments
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="Peak learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.1,
                       help="Weight decay for AdamW")
    parser.add_argument("--beta1", type=float, default=0.9,
                       help="Beta1 for AdamW")
    parser.add_argument("--beta2", type=float, default=0.95,
                       help="Beta2 for AdamW")
    
    # Training arguments
    parser.add_argument("--use_tie_weights", action="store_true",
                       help="Tie embedding and lm_head weights")
    # parser.add_argument("--clip_range", type=float, default=None,
    #                    help="Gradient clipping range")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                       help="Max gradient norm (global L2); set to 0 to disable")
    parser.add_argument("--freeze_llm", action="store_true",
                       help="Freeze all LLM parameters")
    parser.add_argument("--enable_gradient_checkpointing", action="store_true",
                       help="Enable gradient checkpointing")
    parser.add_argument("--allow_random_init_params", type=str, default='',
                       help="Allow random initialization for specified parameters")
    parser.add_argument("--logging_per_step", type=int, default=100,
                       help="Number of steps to log training info")
    parser.add_argument("--seed", type=int, default=123,
                       help="Random seed")
    parser.add_argument("--monitor_datasource_loss", action="store_true",
                       help="Monitor loss of each datasource")
    parser.add_argument("--monitor_datasource_cnt", action="store_true",
                       help="Monitor count of each datasource")
    parser.add_argument("--use_chunked_loss_computer", action="store_true",
                       help="Use chunked loss computer")
    # BC (Behavior-Contrastive) 联合训练
    parser.add_argument("--bc_data", type=str, default=None,
                       help="BC raw JSONL or prebuilt paired-pack directory")
    parser.add_argument("--bc_reference_dir", type=str, default=None,
                       help="Aligned frozen-SFT full-history CE sidecars for BC packs")
    parser.add_argument("--bc_system_prompt", type=str, default=None,
                       help="BC 用 system prompt 文件")
    parser.add_argument("--bc_lambda", type=float, default=1.0, help="BC loss 权重")
    parser.add_argument("--bc_margin", type=float, default=0.3, help="BC margin m")
    parser.add_argument("--bc_invariance_weight", type=float, default=0.0,
                       help="Weight of matched-control invariance loss (0 keeps legacy BC)")
    parser.add_argument("--bc_full_anchor_weight", type=float, default=0.0,
                       help="Weight of frozen-reference full-history calibration loss")
    parser.add_argument("--bc_control_epsilon", type=float, default=0.05,
                       help="Tolerance for |CE(control)-CE(full)|")
    parser.add_argument("--bc_batch_size", type=int, default=4, help="每步 BC 样本数")
    # Response-level on-policy distillation with group-normalized set rewards.
    parser.add_argument("--opd_data", type=str, default=None,
                       help="Student rollout JSONL for group-reward OPD")
    parser.add_argument("--opd_reference_dir", type=str, default=None,
                       help="Frozen rollout-policy token log-probability directory")
    parser.add_argument("--opd_system_prompt", type=str, default=None,
                       help="System prompt used to render OPD rollout sequences")
    parser.add_argument("--opd_advantage_key", type=str, default="ba_advantage",
                       choices=["value_advantage", "ba_advantage"],
                       help="Which group-normalized teacher reward drives OPD")
    parser.add_argument("--opd_lambda", type=float, default=0.1,
                       help="Weight of the OPD auxiliary objective")
    parser.add_argument("--opd_clip_epsilon", type=float, default=0.2,
                       help="PPO probability-ratio clipping radius")
    parser.add_argument("--opd_kl_beta", type=float, default=0.02,
                       help="Weight of sampled KL to the rollout policy")
    parser.add_argument("--opd_seed", type=int, default=20261012,
                       help="Shared deterministic rollout order for OPD arms")
    parser.add_argument("--opd_schedule_mode", type=str, default="legacy",
                       choices=["legacy", "full_padded"],
                       help="Complete-group scheduling policy for group OPD")

    # Streaming training arguments
    parser.add_argument("--streaming_data_dir", type=str, default=None,
                       help="Streaming shard directory (scan *.parquet.ready)")
    parser.add_argument("--streaming_consumed_file", type=str, default=None,
                       help="Consumed shards tracking JSON")
    parser.add_argument("--supplementary_metrics", action="store_true",
                       help="Enable SID accuracy, leakage, triple legality, embed norm")
    parser.add_argument("--validate_every_n_steps", type=int, default=200,
                       help="Run validation loss every N steps (0=disable)")
    parser.add_argument("--generative_eval_every", type=int, default=0,
                       help="Run beam-search generative Recall@K every N steps (0=disable). "
                            "Lightweight; recommended a coarse multiple like 1000.")
    parser.add_argument("--generative_eval_samples", type=int, default=32,
                       help="Number of align samples for generative Recall@K")
    parser.add_argument("--generative_eval_beams", type=int, default=8,
                       help="Beam width / candidates for generative Recall@K (Recall@1 & Recall@beams)")
    parser.add_argument("--keep_last_checkpoints", type=int, default=0,
                       help="Checkpoint retention: keep this many most-recent checkpoints "
                            "plus all checkpoints on the Pareto frontier of eval metrics "
                            "(0=disable pruning, keep everything)")
    parser.add_argument("--max_keep_checkpoints", type=int, default=0,
                       help="Hard cap on total kept checkpoints (0=unlimited). Bounds disk "
                            "even when the Pareto frontier is large; drops non-recent "
                            "frontier checkpoints worst-first by val_loss.")
    # Profiling arguments

    # Profiling arguments
    parser.add_argument("--enable_profiler", action="store_true",
                       help="Enable PyTorch profiler for performance analysis")
    
    return parser


class StateDictConverter:
    """Converter for state dict transformations (identity by default)."""
    
    def convert(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Convert state dict (e.g., for loading)."""
        return state_dict
    
    def revert(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Revert state dict (e.g., for saving)."""
        return state_dict


def _init_profiler(output_dir: str, enable: bool = False) -> Optional[torch.profiler.profile]:
    """Initialize PyTorch profiler.
    
    Args:
        output_dir: Directory to save profiler traces
        enable: Whether to enable the profiler. If False, returns None.
    
    Returns:
        PyTorch profiler instance if enabled, None otherwise.
    """
    if not enable:
        return None
    
    if not os.path.exists(output_dir):
        if dist.get_rank() == 0:
            os.makedirs(output_dir, exist_ok=True)
    
    def trace_handler(prof):
        prof.export_chrome_trace(
            os.path.join(output_dir, f"{prof.step_num}_w{dist.get_rank()}.json")
        )
    
    # Profiler schedule: wait 50 steps, warmup 1 step, profile 10 steps, repeat once
    # This avoids profiling initialization overhead and captures representative performance
    return torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=torch.profiler.schedule(wait=50, warmup=1, active=10, repeat=1),
        on_trace_ready=trace_handler,
    )


def save_model_checkpoint(
    save_dir: str,
    tag: str,
    global_step: int,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    dataloader: Optional[object],
    app_state: AppState,
    dist_checkpointer: DistributedCheckpointer,
) -> None:
    """Save FSDP+TP model checkpoint.
    
    Args:
        save_dir: Save directory
        tag: Checkpoint tag
        global_step: Global training step
        optimizer: Optimizer instance
        lr_scheduler: Learning rate scheduler
        dataloader: Optional dataloader for state saving
        app_state: Application state
        dist_checkpointer: Distributed checkpointer
    """
    if dist.get_rank() == 0:
        os.makedirs(save_dir, exist_ok=True)
    
    ckpt_path = os.path.join(save_dir, tag)
    if dist.get_rank() == 0:
        os.makedirs(ckpt_path, exist_ok=True)
        with open(os.path.join(save_dir, "latest"), "w") as f:
            f.write(tag)
    
    try:
        # Save model checkpoint
        # NOTE: save_async=True issues DCP planning collectives from a background
        # thread on the DEFAULT NCCL process group, which interleaves with the
        # main training loop's NCCL collectives and deadlocks (NCCL requires the
        # same collective enqueue order on every rank). This manifested as a
        # ProcessGroupNCCL watchdog timeout (~480s) around the first save after
        # resume (~step 200). Use synchronous save; the pause is negligible for
        # a 1.7B model on 2 GPUs. If async is needed, pass a dedicated gloo
        # process group to DistributedCheckpointer instead of the default one.
        dist_checkpointer.save_checkpoint(
            state_dict={"app": app_state},
            output_dir=ckpt_path,
            tag=str(global_step),
            save_async=False
        )
        
        # Save dataloader state
        if dataloader is not None:
            try:
                dataloader_state = {"dataloader_state_dict": dataloader.state_dict()}
                dataloader_path = os.path.join(ckpt_path, "dataloader_ckpt")
                if dist.get_rank() == 0:
                    os.makedirs(dataloader_path, exist_ok=True)
                dist.barrier()

                torch.save(
                    dataloader_state,
                    os.path.join(dataloader_path, f"rank{dist.get_rank()}.pt")
                )
                print_rank_0(f"Saved dataloader state to {dataloader_path}")
            except Exception as e:
                logger.error(f"Failed to save dataloader state: {e}", exc_info=True)
        
        # Save optimizer and scheduler state
        optimizer_path = os.path.join(ckpt_path, "optimizer_ckpt")
        optimizer_state = {
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": lr_scheduler.state_dict(),
        }
        if dist.get_rank() == 0:
            os.makedirs(optimizer_path, exist_ok=True)
        dist.barrier()
        torch.save(
            optimizer_state,
            os.path.join(optimizer_path, f"rank{dist.get_rank()}.pt")
        )
        print_rank_0(f"Saved optimizer state to {optimizer_path}")
        
    except Exception as e:
        logger.error(f"Failed to save checkpoint: {e}", exc_info=True)
        raise
    finally:
        dist.barrier()


def initialize_distributed() -> Tuple[int, int, int]:
    """Initialize distributed training environment.
    
    Returns:
        Tuple of (rank, world_size, local_rank)
    """
    rank = int(os.environ.get("OMPI_COMM_WORLD_RANK", 0))
    world_size = int(os.environ.get("OMPI_COMM_WORLD_SIZE", 0))
    local_rank = int(os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK", 0))
    
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(
        rank=rank,
        world_size=world_size,
        timeout=PROCESS_GROUP_TIMEOUT
    )
    
    return rank, world_size, local_rank


def initialize_model(
    args,
    device_mesh: DeviceMesh,
    state_dict: Optional[Dict[str, torch.Tensor]],
    converter: StateDictConverter,
) -> torch.nn.Module:
    """Initialize and shard model.
    
    Args:
        args: Training arguments
        device_mesh: Device mesh for distributed training
        state_dict: Optional pretrained state dict
        converter: State dict converter
    
    Returns:
        Initialized and sharded model
    """
    # Create model on meta device
    with set_default_dtype(torch.bfloat16), torch.device("meta"), init_empty_weights():
        config = AutoConfig.from_pretrained(args.model_dir, trust_remote_code=True)
        config._attn_implementation = "flash_attention_2"
        config.use_cache = False
        config.chunked_loss_computer = args.use_chunked_loss_computer
        model = eval(args.model_class)(config)
    
    # Verify all parameters are on meta device
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        assert tensor.device == torch.device("meta"), "All tensors must be on meta device"
    
    # Enable gradient checkpointing if requested
    if args.enable_gradient_checkpointing:
        print_rank_0("Enable gradient checkpointing")
        set_activation_checkpointing(
            model, auto_wrap_policy=eval(args.model_class).wrap_modules
        )
    
    # Convert to fp32 if needed
    if args.use_fp32_weight:
        model = model.float()
    
    # Shard model with FSDP
    shard_model(
        model=model,
        cpu_offload=False,
        reshard_after_forward=args.reshard_after_forward,
        dp_mesh=device_mesh,
        fp32_weight=args.use_fp32_weight,
        model_class=args.model_class,
        fp32_reduce=args.use_fp32_reduce
    )
    dist.barrier()
    
    # Load state dict
    with Timer("Load state dict"):
        load_from_full_model_state_dict(
            model=model,
            full_sd=state_dict,
            allow_random_init_params=args.allow_random_init_params,
            use_tie_weights=args.use_tie_weights
        )
    
    # Tie weights if requested
    # Sharing weights between embedding and output projection can reduce parameters
    # and improve training stability for some models
    if args.use_tie_weights:
        model.lm_head.weight = model.model.embed_tokens.weight
        # Verify weight tying: check if there are any differences (should be ~0)
        diff_weight = model.lm_head.weight - model.model.embed_tokens.weight
        diff_weight_cnt = (diff_weight.full_tensor().abs() > 1e-6).float().sum()
        print_rank_0(
            f"diff_weight_cnt: {diff_weight_cnt.item()}, "
            f"diff_weight_ratio: {diff_weight_cnt.item() / model.lm_head.weight.numel():.4f}"
        )
    
    # Initialize RoPE
    with torch.device(torch.cuda.current_device()):
        for m in model.modules():
            if hasattr(m, "rope_init"):
                print_rank_0("Initialize RoPE")
                m.rope_init()
            elif hasattr(m, "inv_freq"):
                print_rank_0(f"Initialize RoPE inv_freq for {m.__class__.__name__}")
                from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
                rope_type = getattr(m, "rope_type", "default")
                rope_init_fn = ROPE_INIT_FUNCTIONS[rope_type]
                inv_freq, attention_scaling = rope_init_fn(
                    m.config, device=torch.cuda.current_device()
                )
                m.register_buffer("inv_freq", inv_freq, persistent=False)
                m.attention_scaling = attention_scaling
    
    # Freeze parameters if requested
    # When freeze_llm is enabled, only embedding and output head are trainable
    # This is useful for embedding-only fine-tuning or when using start_optimize_embedding_index
    if args.freeze_llm:
        assert args.start_optimize_embedding_index > 0
        for name, param in model.named_parameters():
            if "embed_tokens" in name or "lm_head" in name:
                param.requires_grad = True  # Only embeddings and output head are trainable
            else:
                param.requires_grad = False  # Freeze all transformer layers
    
    # Print trainable parameters
    for name, param in model.named_parameters():
        if param.requires_grad:
            print_rank_0(f"Trainable parameter: {name}")
    print_rank_0("=" * 50)
    
    return model


def load_model_checkpoint(
    args,
    app_state: AppState,
    dist_checkpointer: DistributedCheckpointer,
    converter: StateDictConverter,
) -> None:
    """Load model checkpoint from distributed checkpoint.
    
    Args:
        args: Training arguments
        app_state: Application state
        dist_checkpointer: Distributed checkpointer
        converter: State dict converter
    """
    ckpt_path = os.path.join(args.resume_from, args.resume_from_tag)
    if not os.path.exists(ckpt_path):
        raise ValueError(f"Checkpoint path {ckpt_path} does not exist")
    
    state_dict = {"app": app_state.set_call_back(converter.convert)}
    dist_checkpointer.load_checkpoint(
        state_dict=state_dict,
        checkpoint_dir=args.resume_from,
        tag=args.resume_from_tag
    )
    print_rank_0("Successfully loaded model using distributed checkpoint")


def load_optimizer_checkpoint(
    args,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
) -> None:
    """Load optimizer and scheduler state from checkpoint.
    
    Args:
        args: Training arguments
        optimizer: Optimizer instance
        lr_scheduler: Learning rate scheduler
    """
    optimizer_state_dict_path = os.path.join(
        args.resume_from, "optimizer_ckpt", f"rank{dist.get_rank()}.pt"
    )
    if os.path.exists(optimizer_state_dict_path):
        optimizer_state_dict = torch.load(optimizer_state_dict_path)
        lr_scheduler.load_state_dict(optimizer_state_dict["scheduler_state_dict"])
        optimizer.load_state_dict(optimizer_state_dict["optimizer_state_dict"])
        # LambdaLR.state_dict restores base_lrs / last_epoch, but lr_lambdas are
        # empty dicts (functools.partial). Resume therefore keeps THIS run's
        # cosine closures while inheriting the ckpt peak LR. Rebind base_lrs to
        # --learning_rate so a new peak/floor (e.g. constant min_lr) takes effect.
        peak = float(args.learning_rate)
        lr_scheduler.base_lrs = [peak for _ in optimizer.param_groups]
        epoch = int(getattr(lr_scheduler, "last_epoch", 0))
        applied = []
        for pg, fn in zip(optimizer.param_groups, lr_scheduler.lr_lambdas):
            lr = peak * float(fn(epoch))
            pg["lr"] = lr
            applied.append(lr)
        lr_scheduler._last_lr = applied
        print_rank_0(
            f"Successfully loaded optimizer and scheduler state from {optimizer_state_dict_path}"
        )
        print_rank_0(
            f"[LR] rebound base_lrs={peak:g} last_epoch={epoch} applied_lr={applied[0]:.3e}"
        )
    else:
        print_rank_0(f"Warning: Optimizer checkpoint {optimizer_state_dict_path} does not exist")


def load_dataloader_checkpoint(args) -> Optional[Dict]:
    """Load dataloader state from checkpoint.
    
    Args:
        args: Training arguments
    
    Returns:
        Dataloader state dict if found, None otherwise
    """
    dataloader_resume_path = os.path.join(
        args.resume_from, "dataloader_ckpt", f"rank{dist.get_rank()}.pt"
    )
    if os.path.exists(dataloader_resume_path):
        try:
            dataloader_state_dict = torch.load(dataloader_resume_path)["dataloader_state_dict"]
            print_rank_0(f"Successfully loaded dataloader state from {dataloader_resume_path}")
            return dataloader_state_dict
        except Exception as e:
            print_rank_0(f"Error loading dataloader checkpoint: {e}")
            return None
    else:
        print_rank_0(f"Warning: Dataloader checkpoint {dataloader_resume_path} does not exist")
        print_rank_0("Will start training without resuming dataloader state")
        return None


def load_checkpoint(
    args,
    app_state: AppState,
    dist_checkpointer: DistributedCheckpointer,
    converter: StateDictConverter,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
) -> Tuple[Optional[Dict], int]:
    """Load checkpoint if resuming training.
    
    This function orchestrates loading of model, optimizer, scheduler, and dataloader
    checkpoints. It delegates to specialized functions for each component.
    
    Args:
        args: Training arguments
        app_state: Application state
        dist_checkpointer: Distributed checkpointer
        converter: State dict converter
        optimizer: Optimizer instance
        lr_scheduler: Learning rate scheduler
    
    Returns:
        Tuple of (dataloader_state_dict, global_step)
    """
    dataloader_state_dict = None
    global_step = 0
    
    if args.resume_from_tag:
        ckpt_path = os.path.join(args.resume_from, args.resume_from_tag)
        if args.resume_training_state:
            global_step = int(args.resume_from_tag.split("step")[-1])
            print_rank_0(
                f"Resume from checkpoint: {ckpt_path}, global_step={global_step}"
            )
        else:
            print_rank_0(
                f"Resume model weights only from checkpoint: {ckpt_path}, "
                "global_step stays at 0"
            )
        
        # Load model checkpoint
        load_model_checkpoint(args, app_state, dist_checkpointer, converter)
        
        # Load optimizer, scheduler, and dataloader state if requested
        # Note: resume_training_state controls whether to restore the full training state
        # including optimizer momentum, scheduler step, and dataloader position.
        # This allows seamless continuation of training from a checkpoint.
        if args.resume_training_state:
            load_optimizer_checkpoint(args, optimizer, lr_scheduler)
            dataloader_state_dict = load_dataloader_checkpoint(args)
    
    return dataloader_state_dict, global_step


def compute_forward_backward(
    model: torch.nn.Module,
    batch: Dict,
    compute_loss_fn,
    loss_fn: CrossEntropyLoss,
    args,
    embedding_masker: Optional[EmbeddingGradientMasker],
    optimizer: torch.optim.Optimizer,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute forward and backward pass.
    
    Args:
        model: Model instance
        batch: Input batch
        compute_loss_fn: Loss computation function
        loss_fn: Loss function instance
        args: Training arguments
        embedding_masker: Optional embedding gradient masker
        optimizer: Optimizer instance
    
    Returns:
        Tuple of (loss, per_token_loss)
    """
    input_ids = batch["input_ids"]
    loss_mask = batch["loss_mask"]
    attention_mask = batch.get("attention_mask", None)
    cu_seqlens = batch.get("cu_seqlens", None)
    position_ids = batch.get("position_ids", None)
    
    # Prepare labels
    # Zero out padding tokens (input_ids <= 0) to avoid computing loss on them
    input_ids = input_ids * (input_ids > 0).to(torch.int64, non_blocking=True)
    # Forward pass
    with Timer("Fwd"):
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=None,
            cu_seqlens=cu_seqlens,
            position_ids=position_ids,
        )
        
        logits = output.logits
        
        # Shift labels for next token prediction
        # For causal LM, we predict token[i] given tokens[0:i], so labels need to be shifted
        # by one position: label[i] should correspond to input[i+1]
        pad = torch.full(
            (input_ids.shape[0], 1),
            loss_fn.ignore_index,
            dtype=input_ids.dtype
        ).to(device=input_ids.device, non_blocking=True)
        labels = torch.cat([input_ids[:, 1:], pad], dim=-1)
        # Update labels: use input_ids where loss_mask==1, ignore_index where loss_mask==0
        # This allows selective loss computation on specific tokens (e.g., excluding special tokens)
        labels = labels * loss_mask + loss_fn.ignore_index * (1 - loss_mask)
        
        loss, per_token_loss = compute_loss_fn(logits, labels=labels)
        per_token_loss = per_token_loss.to(loss.device)
    
    # Backward pass
    with Timer("bwd"):
        loss.backward()
        
        # Apply gradient mask for embedding layers if needed
        # When start_optimize_embedding_index > 0, only embeddings with index >= threshold are trainable
        # This allows progressive unfreezing of embeddings during training
        if args.start_optimize_embedding_index > 0 and embedding_masker is not None:
            embedding_masker.apply_gradient_mask(optimizer)
        
        # clip_grad_by_value(model, args.clip_range)
        if (args.max_grad_norm and args.max_grad_norm > 0
                and not args.bc_data and not args.opd_data):
            clip_grad_norm(model, args.max_grad_norm)
    
    return loss, per_token_loss, logits.detach(), labels.detach()


def compute_metrics(
    batch: Dict,
    loss: torch.Tensor,
    per_token_loss: torch.Tensor,
    loss_mask: torch.Tensor,
    loss_fn: CrossEntropyLoss,
    args,
    metrics: TrainingMetrics,
) -> Tuple[float, float, float, int, int, int]:
    """Compute and accumulate training metrics.
    
    Args:
        batch: Input batch
        loss: Loss tensor
        per_token_loss: Per-token loss tensor
        loss_mask: Loss mask tensor
        loss_fn: Loss function instance
        args: Training arguments
        metrics: Training metrics tracker
    
    Returns:
        Tuple of (avg_loss, avg_itemic_token_loss, avg_text_token_loss,
                 num_tokens, num_samples, num_valid_tokens)
    """
    input_ids = batch["input_ids"]
    cu_seqlens = batch.get("cu_seqlens", None)
    itemic_id_mask = batch.get("itemic_id_mask", None)
    data_source = batch.get("data_source", None)
    sample_idx = batch["sample_idx"]
    
    # Compute token metrics
    token_count = input_ids.numel()
    num_samples = len(cu_seqlens) - 1 if cu_seqlens is not None else 1
    
    # Calculate number of valid tokens (tokens with loss_mask == 1)
    # Works for both 1D (flattened) and 2D (batch, seq_len) loss_mask
    num_valid_tokens = (loss_mask == 1).sum().item()
    
    # Aggregate metrics across all ranks
    token_metrics = torch.tensor(
        [token_count, num_samples, num_valid_tokens]
    ).cuda(non_blocking=True)
    dist.all_reduce(
        token_metrics, op=dist.ReduceOp.SUM, group=None
    )
    num_tokens, num_samples, num_valid_tokens = (
        token_metrics.detach().cpu().numpy()
    )
    
    # Update metrics
    metrics.update(num_tokens, num_samples, num_valid_tokens)
    metrics.period_num_steps += 1
    
    # Compute average loss for this step
    avg_loss = loss.detach()
    dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
    avg_loss = avg_loss.item() / dist.get_world_size()
    metrics.period_sum_loss += avg_loss
    
    # Compute itemic and text token losses (logging only; does not affect grads).
    # MUST intersect with loss_mask: per_token_loss is 0 on ignore positions, but
    # prompt/history still contains many itemic/text ids. Averaging over the full
    # itemic_id_mask (without loss_mask) dilutes metrics by ~valid_token_ratio
    # (~2-3% in SFT) and makes itemic/text look artificially flat vs training/loss.
    if itemic_id_mask is not None:
        itemic_id_mask = itemic_id_mask.view(per_token_loss.shape).to(dtype=per_token_loss.dtype)
        valid_mask = loss_mask.view(per_token_loss.shape).to(dtype=per_token_loss.dtype)
        # Supervised itemic / text positions only
        itemic_sup = itemic_id_mask * valid_mask
        text_sup = (1.0 - itemic_id_mask) * valid_mask
        avg_itemic_token_loss = (itemic_sup * per_token_loss).sum() / (itemic_sup.sum() + 1e-6)
        avg_text_token_loss = (text_sup * per_token_loss).sum() / (text_sup.sum() + 1e-6)
        dist.all_reduce(avg_itemic_token_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(avg_text_token_loss, op=dist.ReduceOp.SUM)
        avg_itemic_token_loss = avg_itemic_token_loss.item() / dist.get_world_size()
        avg_text_token_loss = avg_text_token_loss.item() / dist.get_world_size()
    else:
        avg_itemic_token_loss = 0.0
        avg_text_token_loss = avg_loss
    
    metrics.period_sum_itemic_token_loss += avg_itemic_token_loss
    metrics.period_sum_text_token_loss += avg_text_token_loss

    # Monitor data source metrics
    if args.monitor_datasource_loss and data_source is not None:
        local_sample_idx = sample_idx.squeeze()
        unique_sample_idx = local_sample_idx.unique()
        # Get local loss mask for valid token counting
        local_loss_mask = loss_mask.view_as(local_sample_idx)
        for s_idx in unique_sample_idx:
            if s_idx < 0:
                continue
            mask = local_sample_idx == s_idx
            # Valid supervised tokens in this sample (same mask as training/loss)
            valid_in_sample = mask & (local_loss_mask != 0)
            sum_loss = per_token_loss.view_as(local_sample_idx)[valid_in_sample].sum()
            key = data_source[int(s_idx.item())]
            metrics.period_data_source_loss[key] += sum_loss.item()
            metrics.period_data_source_tokens[key] += mask.sum().item()
            metrics.period_valid_data_source_tokens[key] += valid_in_sample.sum().item()
    
    if args.monitor_datasource_cnt and data_source is not None:
        for data_source_name in data_source:
            metrics.local_period_data_source_samples[data_source_name] += 1
    
    return avg_loss, avg_itemic_token_loss, avg_text_token_loss, int(num_tokens), int(num_samples), int(num_valid_tokens)


def log_training_step(
    global_step: int,
    metrics: TrainingMetrics,
    args,
    lr_scheduler,
    grad_norm: float,
    period_start_time: float,
    training_start_time: float,
    mfu_stats: MFUStats,
    step_time_tracker: TimeTracker,
    iteration_time_tracker: TimeTracker,
    epoch_idx: int,
    tb_logger: TensorBoardLogger,
    chunked_loss_computer: Optional[ChunkedLossComputer],
    supp_tracker=None,
) -> float:
    """Log training step metrics.
    
    Args:
        global_step: Global training step
        metrics: Training metrics tracker
        args: Training arguments
        lr_scheduler: Learning rate scheduler
        grad_norm: Gradient norm
        period_start_time: Start time of the current logging period
        training_start_time: Start time of the entire training run
        mfu_stats: MFU statistics tracker
        step_time_tracker: Time tracker for training steps (tracks forward/backward/optimizer)
        iteration_time_tracker: Time tracker for data iteration (tracks data loading)
        epoch_idx: Current epoch index
        tb_logger: TensorBoard logger
        chunked_loss_computer: Optional chunked loss computer
    
    Returns:
        Updated period_start_time for next logging period
    """
    end_time = time.time()
    model_lrs = lr_scheduler.get_last_lr()
    learning_rate = model_lrs[0]
    
    # Compute performance metrics for the logging period
    period_duration = end_time - period_start_time
    period_num_steps = max(metrics.period_num_steps, 1)  # Avoid division by zero
    
    # Current period metrics (_current): reflect performance in the current logging period
    # These metrics show recent performance and can fluctuate with short-term variations
    sec_per_step = period_duration / period_num_steps
    tokens_per_sec_per_gpu_current = (
        metrics.period_num_tokens / period_duration / dist.get_world_size()
    )
    samples_per_sec_per_gpu_current = (
        metrics.period_num_samples / period_duration / dist.get_world_size()
    )
    samples_per_step_per_gpu_current = (
        metrics.period_num_samples / period_num_steps / dist.get_world_size()
    )
    valid_tokens_per_sec_per_gpu_current = (
        metrics.period_num_valid_tokens / period_duration / dist.get_world_size()
    )
    
    # Average metrics (_avg): reflect average performance over entire training
    # These metrics smooth out short-term fluctuations and include all overhead
    # (checkpoint saving, logging, etc.), providing a more stable view of overall performance
    samples_per_step_per_gpu_avg = (
        metrics.total_num_samples / dist.get_world_size() / max(global_step, 1)
    )
    samples_per_sec_per_gpu_avg = (
        metrics.total_num_samples / dist.get_world_size() / (end_time - training_start_time)
    )
    tokens_per_step_per_gpu_avg = (
        metrics.total_num_tokens / dist.get_world_size() / max(global_step, 1)
    )
    tokens_per_sec_per_gpu_avg = (
        metrics.total_num_tokens / dist.get_world_size() / (end_time - training_start_time)
    )
    
    # Compute average losses over the logging period
    avg_loss = metrics.period_sum_loss / period_num_steps
    avg_itemic_token_loss = metrics.period_sum_itemic_token_loss / period_num_steps
    avg_text_token_loss = metrics.period_sum_text_token_loss / period_num_steps
    
    # Supplementary metrics: SID accuracy, leakage, triple legality, embed norm
    if args.supplementary_metrics:
        # Accumulate period-level supplementary metrics (computed per-step via forward hooks)
        # These are already in metrics.supplementary_accum or we compute them on-demand
        pass  # Hook point for future per-step accumulation

    # Reduce data source metrics across all ranks
    period_data_source_loss = dist_reduce_dict(metrics.period_data_source_loss)
    period_data_source_tokens = dist_reduce_dict(metrics.period_data_source_tokens)
    period_valid_data_source_tokens = dist_reduce_dict(metrics.period_valid_data_source_tokens)
    total_data_source_samples = dist_reduce_dict(
        metrics.local_period_data_source_samples, group=None
    )
    # Update total data source tokens
    for ds_key, ds_num_tokens in period_data_source_tokens.items():
        metrics.total_data_source_tokens[ds_key] += ds_num_tokens
    
    # Build log dictionary
    log_dict = {
        "training/loss": avg_loss,
        "training/itemic_token_loss": avg_itemic_token_loss,
        "training/text_token_loss": avg_text_token_loss,
        "training/grad_norm": grad_norm,
        "training/learning_rate": learning_rate,
        "perf/sec_per_step": sec_per_step,
        "perf/tokens_per_sec_per_gpu_current": tokens_per_sec_per_gpu_current,
        "perf/samples_per_sec_per_gpu_current": samples_per_sec_per_gpu_current,
        "perf/total_num_tokens": metrics.total_num_tokens,
        "perf/total_num_samples": metrics.total_num_samples,
        "perf/num_sample_per_gpu": metrics.total_num_samples / dist.get_world_size(),
        "perf/samples_per_step_per_gpu_current": samples_per_step_per_gpu_current,
        # Note: num_sample_per_sec_per_gpu is the same as samples_per_sec_per_gpu_current
        # Keeping for backward compatibility, but samples_per_sec_per_gpu_current should be used
        "perf/num_sample_per_sec_per_gpu": samples_per_sec_per_gpu_current,
        "perf/valid_total_num_tokens": metrics.total_num_valid_tokens,
        "perf/valid_tokens_per_sec_per_gpu_current": valid_tokens_per_sec_per_gpu_current,
        "perf/valid_token_ratio": metrics.total_num_valid_tokens / metrics.total_num_tokens,
        **mfu_stats.mfu(period_duration, global_step),
        "perf/samples_per_step_per_gpu_avg": samples_per_step_per_gpu_avg,
        "perf/samples_per_sec_per_gpu_avg": samples_per_sec_per_gpu_avg,
        "perf/tokens_per_step_per_gpu_avg": tokens_per_step_per_gpu_avg,
        "perf/tokens_per_sec_per_gpu_avg": tokens_per_sec_per_gpu_avg,
        "perf/epoch_idx": epoch_idx,
    }
    
    # Get ticker statistics
    ticker_stats = {}
    for t in [step_time_tracker, iteration_time_tracker]:
        ticker_stats.update(t.stat())
    
    # Supplementary metrics
    if supp_tracker is not None:
        supp_metrics = supp_tracker.compute_log_dict(global_step)
        log_dict.update(supp_metrics)

    # Log to TensorBoard
    tb_logger.log(
        global_step,
        log_dict,
        ticker_stats,
        period_data_source_loss if args.monitor_datasource_loss else {},
        period_data_source_tokens if args.monitor_datasource_cnt else {},
        total_data_source_samples if args.monitor_datasource_cnt else {},
        period_valid_data_source_tokens if args.monitor_datasource_loss else {},
    )
    
    # Print a compact one-line summary to console
    # Full metrics are logged to TensorBoard for detailed analysis
    elapsed = end_time - training_start_time
    elapsed_str = f"{int(elapsed // 3600):02d}:{int((elapsed % 3600) // 60):02d}:{int(elapsed % 60):02d}"
    print_rank_0(
        f"[Step {global_step:5d}] "
        f"loss={avg_loss:.4f} "
        f"itemic_loss={avg_itemic_token_loss:.4f} "
        f"text_loss={avg_text_token_loss:.4f} "
        f"lr={learning_rate:.2e} "
        f"grad_norm={grad_norm:.2f} "
        f"tokens/s/gpu={tokens_per_sec_per_gpu_current:.0f} "
        f"samples/s/gpu={samples_per_sec_per_gpu_current:.1f} "
        f"sec/step={sec_per_step:.2f} "
        f"elapsed={elapsed_str}")
    logger.info(
        "Full metrics: %s",
        json.dumps({k: v for k, v in log_dict.items() if isinstance(v, (int, float, bool))})
    )
    
    return end_time


def train():
    """Main training function."""
    parser = get_argument_parser()
    args = parser.parse_args()
    
    # Validate arguments
    assert args.learning_rate > 0.0, "Learning rate must be positive"
    assert args.save_checkpoint_per_step > 0, "save_checkpoint_per_step must be positive"
    
    # Load extra save steps (day boundaries etc.) once at startup
    _extra_save_steps = set()
    if getattr(args, "save_at_steps_file", None) and os.path.isfile(args.save_at_steps_file):
        try:
            import json as _json_sas
            _sas = _json_sas.load(open(args.save_at_steps_file))
            _extra_save_steps = set(_sas.get("boundary_steps", []))
            print(f"[Config] Loaded {len(_extra_save_steps)} extra save steps from {args.save_at_steps_file}")
        except Exception as e:
            print(f"[Config] WARNING: Failed to load save_at_steps_file: {e}")
    args._extra_save_steps = _extra_save_steps
    args._extra_save_steps_list = sorted(_extra_save_steps)  # JSON-serializable copy
    
    # Initialize distributed training
    rank, world_size, local_rank = initialize_distributed()
    device_mesh = init_device_mesh("cuda", mesh_shape=(dist.get_world_size(),))
    
    set_random_seed(args.seed)
    
    # Load dataset configuration
    logger.info(f"Loading dataset config from: {args.dataset_config}")
    with open(args.dataset_config, encoding="utf-8") as f:
        dataset_config = json.loads(f.read())
    dataset = dataset_config.pop("name")
    dataset_config["model_class"] = args.model_class
    if args.max_length:
        dataset_config["max_length"] = args.max_length
    
    # Load pretrained checkpoint
    converter = StateDictConverter()
    state_dict = None
    if dist.get_rank() == 0:
        with set_default_dtype(torch.bfloat16):
            state_dict = load_hf_checkpoint(args.model_dir)
            state_dict = converter.convert(state_dict)
    dist.barrier()
    
    # Save training arguments
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    if dist.get_rank() == 0:
        args_dict = {k: (sorted(v) if isinstance(v, set) else v)
                     for k, v in vars(args).items()}
        args_str = json.dumps(args_dict, indent=4, ensure_ascii=False, default=str)
        print_rank_0(f"Training Arguments:\n{args_str}")
        os.makedirs(args.output_dir, exist_ok=True)
        with open(
            os.path.join(args.output_dir, f"args-{timestamp}.json"),
            'w', encoding="utf-8"
        ) as f:
            f.write(args_str + "\n")
    
    # Initialize TensorBoard
    tb_writer = None
    if dist.get_rank() == 0:
        tb_writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "log"))
    
    # Initialize model
    model = initialize_model(args, device_mesh, state_dict, converter)
    if state_dict is not None:
        del state_dict
    
    # Initialize optimizer
    optimizer_grouped_parameters = get_optimizer_grouped_parameters(
        model, learning_rate=args.learning_rate, weight_decay=args.weight_decay
    )
    optimizer = torch.optim.AdamW(
        optimizer_grouped_parameters,
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=1.0e-8
    )
    
    # Initialize embedding gradient masker
    # This allows selective training of embeddings based on token index
    # Useful for fine-tuning where only certain token embeddings should be updated
    embedding_masker = EmbeddingGradientMasker(
        model, model.config, args.start_optimize_embedding_index
    )
    if args.start_optimize_embedding_index > 0:
        # Save frozen embedding parameters to restore after optimizer step
        # This prevents optimizer from updating frozen embeddings
        embedding_masker.save_frozen_params()
    
    # Initialize learning rate scheduler
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.num_training_steps,
        min_lr=args.min_lr
    )
    
    # Initialize checkpointing
    app_state = AppState(model=model)
    dist_checkpointer = DistributedCheckpointer()
    
    # Load checkpoint if resuming
    dataloader_state_dict, global_step = load_checkpoint(
        args, app_state, dist_checkpointer, converter, optimizer, lr_scheduler
    )
    dist.barrier()
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    
    # Save dataset configuration
    if dist.get_rank() == 0:
        with open(
            os.path.join(args.output_dir, f"dataset-{timestamp}.json"),
            'w', encoding="utf-8"
        ) as f:
            f.write(json.dumps(dataset_config, ensure_ascii=False, indent=2) + "\n")
    
    # Build dataloader (skip if streaming — streaming rebuild will handle it)
    dataloader = None
    if not args.streaming_data_dir:
        with Timer("Build dataloader"):
            try:
                dataloader = get_dataloader(name=dataset, **dataset_config)
            except Exception as e:
                logger.error(f"Failed to build dataloader: {e}", exc_info=True)
                raise
            if args.resume_training_state and dataloader_state_dict is not None:
                dataloader.load_state_dict(dataloader_state_dict)
    
    # Initialize profiler
    torch_profiler = _init_profiler(
        output_dir=os.path.join(args.output_dir, "torch_profile"),
        enable=args.enable_profiler
    )
    
    # Initialize loss function
    loss_fn = CrossEntropyLoss(
        ignore_index=-100, return_token_loss=True, shift_labels=False
    )
    compute_loss_fn = loss_fn
    chunked_loss_computer = None
    if args.use_chunked_loss_computer:
        chunked_loss_computer = ChunkedLossComputer(
            lm_head=model.lm_head,
            loss_fn=loss_fn,
            minibatch_size=args.minibatch_size,
            shift_labels=False
        )
        compute_loss_fn = chunked_loss_computer.forward_and_backward

    # BC (Behavior-Contrastive) 设置
    bc_loader = None
    compute_bc_forward_backward = None
    if args.bc_data:
        if args.bc_full_anchor_weight > 0 and not args.bc_reference_dir:
            raise ValueError(
                "--bc_full_anchor_weight > 0 requires --bc_reference_dir"
            )
        if args.bc_reference_dir and not os.path.isdir(args.bc_data):
            raise ValueError("Frozen BC references require a packed --bc_data directory")
        from onerec_llm.training.bc_loss import (
            BCBatchLoader,
            BCPackedLoader,
            compute_bc_forward_backward as _bc_fwd,
            compute_packed_bc_forward_backward as _packed_bc_fwd,
        )
        system = open(args.bc_system_prompt, encoding="utf-8").read() if args.bc_system_prompt else ""
        if os.path.isdir(args.bc_data):
            bc_loader = BCPackedLoader(
                args.bc_data,
                tokenizer,
                system,
                device="cuda",
                rank=dist.get_rank(),
                world_size=dist.get_world_size(),
                max_length=args.max_length,
                include_full=(
                    args.bc_invariance_weight > 0
                    or args.bc_full_anchor_weight > 0
                ),
                reference_dir=args.bc_reference_dir,
            )
            compute_bc_forward_backward = _packed_bc_fwd
            print_rank_0(
                f"[BC packed] global_entries={bc_loader.global_size}, "
                f"packs_per_rank={len(bc_loader)}, "
                f"world_size={dist.get_world_size()}, one_pack_per_step, "
                f"lambda={args.bc_lambda}, margin={args.bc_margin}, "
                f"invariance_weight={args.bc_invariance_weight}, "
                f"full_anchor_weight={args.bc_full_anchor_weight}, "
                f"reference_dir={args.bc_reference_dir}, "
                f"control_epsilon={args.bc_control_epsilon}"
            )
        else:
            bc_loader = BCBatchLoader(
                args.bc_data,
                tokenizer,
                system,
                args.bc_batch_size,
                device="cuda",
                rank=dist.get_rank(),
                world_size=dist.get_world_size(),
                seed=args.seed,
                include_full=(
                    args.bc_invariance_weight > 0
                    or args.bc_full_anchor_weight > 0
                ),
            )
            compute_bc_forward_backward = _bc_fwd
            print_rank_0(
                f"[BC raw] global_entries={bc_loader.global_size}, "
                f"local_entries_per_rank~={len(bc_loader.entries)}, "
                f"world_size={dist.get_world_size()}, batch_per_rank={args.bc_batch_size}, "
                f"lambda={args.bc_lambda}, margin={args.bc_margin}, "
                f"invariance_weight={args.bc_invariance_weight}, "
                f"full_anchor_weight={args.bc_full_anchor_weight}, "
                f"control_epsilon={args.bc_control_epsilon}"
            )

    # Group-reward OPD setup.  Rollouts and frozen token log-probabilities are
    # shared across the V and BA arms; only the advantage column changes.
    opd_loader = None
    compute_group_opd_forward_backward = None
    if args.opd_data:
        if not args.opd_reference_dir or not args.opd_system_prompt:
            raise ValueError(
                "--opd_data requires --opd_reference_dir and --opd_system_prompt"
            )
        from onerec_llm.training.group_opd_loss import (
            GroupOPDLoader,
            compute_group_opd_forward_backward as _opd_fwd,
        )
        opd_system = open(args.opd_system_prompt, encoding="utf-8").read()
        opd_loader = GroupOPDLoader(
            args.opd_data,
            args.opd_reference_dir,
            tokenizer,
            opd_system,
            args.opd_advantage_key,
            device="cuda",
            rank=dist.get_rank(),
            world_size=dist.get_world_size(),
            seed=args.opd_seed,
            max_length=min(args.max_length, 30000),
            schedule_mode=args.opd_schedule_mode,
        )
        compute_group_opd_forward_backward = _opd_fwd
        print_rank_0(
            f"[Group OPD] global_rollouts={opd_loader.global_size}, "
            f"local_rollouts={len(opd_loader)}, "
            f"scheduled_steps={opd_loader.scheduled_steps}, "
            f"scheduled_active_rows={opd_loader.scheduled_active_rows}, "
            f"scheduled_active_users={opd_loader.scheduled_active_users}, "
            f"dummy_slots={opd_loader.scheduled_dummy_slots}, "
            f"complete_group_batches={opd_loader.complete_group_batches}, "
            f"schedule_mode={opd_loader.schedule_mode}, "
            f"advantage={args.opd_advantage_key}, lambda={args.opd_lambda}, "
            f"clip_epsilon={args.opd_clip_epsilon}, kl_beta={args.opd_kl_beta}, "
            f"seed={args.opd_seed}"
        )

    # Initialize training state
    training_start_time = time.time()
    period_start_time = training_start_time
    remaining_debug_samples = 0  # Set to >0 to print sample batch data for debugging
    # Only reset global_step if not resuming from checkpoint
    # If resume_from_tag exists, global_step is already set in load_checkpoint
    if args.resume_from_tag is None:
        global_step = 0
    
    metrics = TrainingMetrics()
    bc_period_stats = {
        "loss_sum": 0.0,
        "rank_loss_sum": 0.0,
        "full_anchor_loss_sum": 0.0,
        "invariance_loss_sum": 0.0,
        "reference_ce_sum": 0.0,
        "ce_full_sum": 0.0,
        "ce_minus_sum": 0.0,
        "ce_ctl_sum": 0.0,
        "delta_target_sum": 0.0,
        "delta_control_sum": 0.0,
        "gap_sum": 0.0,
        "margin_satisfied_sum": 0.0,
        "control_invariant_sum": 0.0,
        "count": 0.0,
    }
    opd_period_stats = {
        "loss_sum": 0.0,
        "policy_loss_sum": 0.0,
        "kl_sum": 0.0,
        "ratio_sum": 0.0,
        "abs_log_ratio_sum": 0.0,
        "clip_fraction_sum": 0.0,
        "advantage_sum": 0.0,
        "abs_advantage_sum": 0.0,
        "token_count": 0.0,
        "sequence_tokens": 0.0,
        "count": 0.0,
    }
    mfu_stats = MFUStats(args)
    # step_time_tracker: tracks time for training steps (forward/backward/optimizer)
    step_time_tracker = TimeTracker(n=args.logging_per_step)
    # iteration_time_tracker: tracks time for data iteration (data loading)
    iteration_time_tracker = TimeTracker(n=args.logging_per_step)
    tb_logger = TensorBoardLogger(tb_writer)

    # Supplementary metrics tracker (validation, SID accuracy, etc.)
    supp_tracker = None
    if args.supplementary_metrics:
        supp_tracker = create_supplementary_tracker(args, model, torch.device("cuda"))

    # Create data iterator (deferred for streaming)
    if dataloader is not None:
        data_iter = iter(dataloader)
        get_next_batch = lambda: next(data_iter)
    else:
        data_iter = None
        get_next_batch = None
    
    # Streaming: rebuild DataLoader on exhaustion
    streaming = args.streaming_data_dir is not None
    consumed_tracker = None
    current_file_list = []
    if streaming:
        from onerec_llm.data.streaming import ConsumedTracker, rebuild_dataloader_if_needed
        consumed_file = args.streaming_consumed_file or os.path.join(args.output_dir, "consumed_shards.json")
        consumed_tracker = ConsumedTracker(consumed_file)

    def _rebuild_dataloader():
        """Rebuild DataLoader from new streaming shards."""
        nonlocal dataloader, data_iter, get_next_batch, current_file_list, global_step
        if not streaming:
            return False
        new_dl, new_files = rebuild_dataloader_if_needed(
            args, dataset_config, args.output_dir, consumed_tracker, current_file_list)
        if new_dl is None:
            return False
        dataloader = new_dl
        data_iter = iter(dataloader)
        get_next_batch = lambda: next(data_iter)
        current_file_list = new_files
        print_rank_0(f"[Streaming] Reloaded DataLoader with {len(new_files)} shards, first shard: {os.path.basename(new_files[0]) if new_files else 'none'}")
        return True

    def _on_data_exhausted():
        """Mark current shards consumed when all processed."""
        if streaming and current_file_list:
            for f in current_file_list:
                consumed_tracker.add(f)
            consumed_tracker.save(global_step)
            print_rank_0(f"[Streaming] Marked {len(current_file_list)} shards consumed at step {global_step}")

    # Initial streaming DataLoader build
    if streaming:
        print_rank_0("[Streaming] Building initial DataLoader from shards...")
        ok = _rebuild_dataloader()
        if not ok:
            print_rank_0("[Streaming] WARNING: No shards found! Training will fail.")
        else:
            print_rank_0(f"[Streaming] Initial DataLoader ready with {len(current_file_list)} shards")

    print_rank_0(f"[Training] Starting loop, streaming={streaming}, steps={args.num_training_steps}")
    # Day-boundary state: require CONFIRM_STEPS consecutive advances before saving.
    # Single-step flickers (empty lagging pack) previously caused false boundaries.
    _prev_min_day = "00000000"  # last confirmed global min day
    _pending_day = None
    _pending_count = 0
    _day_boundary_confirm_steps = int(os.environ.get("DAY_BOUNDARY_CONFIRM_STEPS", "20"))
    _day_boundary_days_seen = set()
    print_rank_0(
        f"[DayBoundary] confirm_steps={_day_boundary_confirm_steps} "
        f"(set DAY_BOUNDARY_CONFIRM_STEPS to override)"
    )
    # Training loop
    while True:
        with contextlib.ExitStack() as ctx:
            if torch_profiler:
                ctx.enter_context(torch_profiler)
            
            step_time_tracker.tick("enter_context(torch_profiler)")
            data_ok = True
            try:
                batch = get_next_batch()
            except StopIteration:
                _on_data_exhausted()
                if _rebuild_dataloader():
                    try:
                        batch = get_next_batch()
                    except StopIteration:
                        data_ok = False
                else:
                    data_ok = False

            # Static file_list (non-streaming) can run dry on one rank first due to
            # uneven shard/token sizes. If that rank alone breaks out of the loop,
            # the others hang forever inside NCCL. Sync exhaustion every step so
            # all ranks stop together; the post-loop final checkpoint then runs.
            exhausted = torch.zeros(1, device="cuda", dtype=torch.int32)
            if not data_ok:
                exhausted.fill_(1)
            dist.all_reduce(exhausted, op=dist.ReduceOp.MAX)
            if int(exhausted.item()) != 0:
                print_rank_0(
                    f"[Training] Data exhausted on at least one rank at "
                    f"step={global_step}; stopping all ranks together "
                    f"(avoids NCCL hang from uneven dataloader drain)."
                )
                break
            step_time_tracker.tick("next_batch")
            
            # Show sample data for debugging
            # Only print from first 8 ranks to avoid log spam (rank 0-7)
            # Sleep based on rank to stagger output and make logs easier to read
            if remaining_debug_samples > 0 and dist.get_rank() <= 8:
                with Timer("Show data"):
                    input_text = tokenizer.decode(batch['input_ids'][0])
                    # Stagger output by rank to avoid interleaved prints (0.3s per rank)
                    time.sleep(float(dist.get_rank()) * 0.3)
                    print(f"Input Text:\n\n{input_text}\n" + "=" * 100 + "\n\n")
                    print_input_info(batch, f"rank{dist.get_rank()}")
                    remaining_debug_samples -= 1
            
            # Move batch to CUDA
            to_cuda(batch)
            step_time_tracker.tick("to_cuda(batch)")
            
            # Update MFU stats
            token_count = batch["input_ids"].numel()
            num_samples = len(batch.get("cu_seqlens", [0, 1])) - 1
            mfu_stats.set(num_tokens=token_count, num_samples=num_samples)
            
            # Forward and backward pass
            loss, per_token_loss, fwd_logits, fwd_labels = compute_forward_backward(
                model, batch, compute_loss_fn, loss_fn, args,
                embedding_masker, optimizer
            )

            # BC loss: raw entries or one synchronized paired pack per rank/step.
            if bc_loader is not None:
                entries = bc_loader.next_batch()
                bc_loss_val, bc_step_stats = compute_bc_forward_backward(
                    model, entries, args.bc_margin, args.bc_lambda,
                    args.bc_invariance_weight, args.bc_control_epsilon,
                    args.bc_full_anchor_weight
                )
                for key in bc_period_stats:
                    bc_period_stats[key] += float(bc_step_stats[key].item())

            # Student-generated interest sets receive one group-normalized
            # teacher advantage.  The same advantage weights every token in
            # the response, so unordered set quality is not converted into an
            # arbitrary token-level ordering target.
            if opd_loader is not None:
                opd_entry = opd_loader.next_batch()
                opd_loss_val, opd_step_stats = compute_group_opd_forward_backward(
                    model,
                    opd_entry,
                    args.opd_lambda,
                    args.opd_clip_epsilon,
                    args.opd_kl_beta,
                )
                for key in opd_period_stats:
                    opd_period_stats[key] += float(opd_step_stats[key].item())

            # Clip the complete SFT + auxiliary gradient once.
            if ((bc_loader is not None or opd_loader is not None)
                    and args.max_grad_norm and args.max_grad_norm > 0):
                clip_grad_norm(model, args.max_grad_norm)

            # Compute metrics
            epoch_idx = batch.get("epoch_idx", torch.tensor([0])).cpu().item()
            avg_loss, avg_itemic_token_loss, avg_text_token_loss, num_tokens, num_samples, num_valid_tokens = compute_metrics(
                batch, loss, per_token_loss, batch["loss_mask"], loss_fn, args, metrics
            )
            
            step_time_tracker.tick("compute_metrics")

            # Accumulate supplementary per-step metrics
            if supp_tracker is not None:
                supp_tracker.accumulate_step(
                    fwd_logits, fwd_labels, batch["loss_mask"], batch.get("itemic_id_mask"))
            
            # Optimizer step
            grad_norm = compute_fsdp_zero2_grad_norm(model)
            optimizer.step()
            
            # Restore frozen parameters after optimizer step
            # This ensures frozen embeddings are not modified by the optimizer
            # even if they were included in the gradient computation
            if args.start_optimize_embedding_index > 0:
                embedding_masker.restore_frozen_params()
            
            lr_scheduler.step()
            optimizer.zero_grad()
            global_step += 1
            step_time_tracker.tick("optimizer.step")
            
            # Per-step console output
            if global_step % args.logging_per_step == 0:
                period_start_time = log_training_step(
                    global_step, metrics, args, lr_scheduler, grad_norm,
                    period_start_time, training_start_time, mfu_stats,
                    step_time_tracker, iteration_time_tracker,
                    epoch_idx, tb_logger, chunked_loss_computer,
                    supp_tracker=supp_tracker
                )
                if bc_loader is not None and bc_period_stats["count"] > 0:
                    bc_stats_tensor = torch.tensor(
                        [
                            bc_period_stats["loss_sum"],
                            bc_period_stats["rank_loss_sum"],
                            bc_period_stats["full_anchor_loss_sum"],
                            bc_period_stats["invariance_loss_sum"],
                            bc_period_stats["reference_ce_sum"],
                            bc_period_stats["ce_full_sum"],
                            bc_period_stats["ce_minus_sum"],
                            bc_period_stats["ce_ctl_sum"],
                            bc_period_stats["delta_target_sum"],
                            bc_period_stats["delta_control_sum"],
                            bc_period_stats["gap_sum"],
                            bc_period_stats["margin_satisfied_sum"],
                            bc_period_stats["control_invariant_sum"],
                            bc_period_stats["count"],
                        ],
                        device="cuda",
                        dtype=torch.float64,
                    )
                    dist.all_reduce(bc_stats_tensor, op=dist.ReduceOp.SUM)
                    bc_count = max(float(bc_stats_tensor[13].item()), 1.0)
                    bc_means = [float(v.item()) / bc_count for v in bc_stats_tensor[:13]]
                    if dist.get_rank() == 0:
                        print(
                            f"[BC Step {global_step:5d}] "
                            f"loss={bc_means[0]:.4f} "
                            f"rank_loss={bc_means[1]:.4f} "
                            f"full_anchor_loss={bc_means[2]:.4f} "
                            f"invariance_loss={bc_means[3]:.4f} "
                            f"ce_reference={bc_means[4]:.4f} "
                            f"ce_full={bc_means[5]:.4f} "
                            f"ce_target_removed={bc_means[6]:.4f} "
                            f"ce_control_removed={bc_means[7]:.4f} "
                            f"delta_target={bc_means[8]:.4f} "
                            f"delta_control={bc_means[9]:.4f} "
                            f"evidence_gap={bc_means[10]:.4f} "
                            f"margin_satisfaction={bc_means[11]:.4f} "
                            f"control_invariant={bc_means[12]:.4f} "
                            f"samples={int(bc_count)}",
                            flush=True,
                        )
                        if tb_writer is not None:
                            tb_writer.add_scalar("bc/loss", bc_means[0], global_step)
                            tb_writer.add_scalar("bc/rank_loss", bc_means[1], global_step)
                            tb_writer.add_scalar("bc/full_anchor_loss", bc_means[2], global_step)
                            tb_writer.add_scalar("bc/invariance_loss", bc_means[3], global_step)
                            tb_writer.add_scalar("bc/ce_reference", bc_means[4], global_step)
                            tb_writer.add_scalar("bc/ce_full", bc_means[5], global_step)
                            tb_writer.add_scalar("bc/ce_target_removed", bc_means[6], global_step)
                            tb_writer.add_scalar("bc/ce_control_removed", bc_means[7], global_step)
                            tb_writer.add_scalar("bc/delta_target", bc_means[8], global_step)
                            tb_writer.add_scalar("bc/delta_control", bc_means[9], global_step)
                            tb_writer.add_scalar("bc/evidence_gap", bc_means[10], global_step)
                            tb_writer.add_scalar("bc/margin_satisfaction", bc_means[11], global_step)
                            tb_writer.add_scalar("bc/control_invariant", bc_means[12], global_step)
                    for key in bc_period_stats:
                        bc_period_stats[key] = 0.0
                # Every rank must enter the collective, including zero-weight
                # padding ranks in the full_padded schedule.  Conditioning on
                # the local count deadlocks active ranks inside all_reduce.
                if opd_loader is not None:
                    opd_keys = [
                        "loss_sum", "policy_loss_sum", "kl_sum", "ratio_sum",
                        "abs_log_ratio_sum", "clip_fraction_sum", "advantage_sum",
                        "abs_advantage_sum", "token_count", "sequence_tokens", "count",
                    ]
                    opd_stats_tensor = torch.tensor(
                        [opd_period_stats[key] for key in opd_keys],
                        device="cuda", dtype=torch.float64,
                    )
                    dist.all_reduce(opd_stats_tensor, op=dist.ReduceOp.SUM)
                    opd_count = max(float(opd_stats_tensor[10].item()), 1.0)
                    opd_means = [float(v.item()) / opd_count for v in opd_stats_tensor[:10]]
                    if dist.get_rank() == 0:
                        print(
                            f"[OPD Step {global_step:5d}] "
                            f"loss={opd_means[0]:.4f} "
                            f"policy_loss={opd_means[1]:.4f} "
                            f"kl={opd_means[2]:.6f} "
                            f"ratio={opd_means[3]:.4f} "
                            f"abs_log_ratio={opd_means[4]:.4f} "
                            f"clip_fraction={opd_means[5]:.4f} "
                            f"advantage={opd_means[6]:.4f} "
                            f"abs_advantage={opd_means[7]:.4f} "
                            f"target_tokens={opd_means[8]:.1f} "
                            f"sequence_tokens={opd_means[9]:.1f} "
                            f"samples={int(opd_count)}",
                            flush=True,
                        )
                        if tb_writer is not None:
                            for name, value in zip(opd_keys[:10], opd_means):
                                tb_writer.add_scalar(f"opd/{name}", value, global_step)
                    for key in opd_period_stats:
                        opd_period_stats[key] = 0.0
                metrics.reset_period_accumulators()
            
            # --- Day boundary detection (synced across ranks) ---
            # GLOBAL min day across ranks; require consecutive confirms before save.
            _day_boundary_save = False
            batch_min_day = batch.get("_min_day", "00000000") if isinstance(batch, dict) else "00000000"
            try:
                _day_int = int(batch_min_day) if str(batch_min_day).isdigit() else 0
            except Exception:
                _day_int = 0
            _day_t = torch.tensor([_day_int], device="cuda", dtype=torch.long)
            dist.all_reduce(_day_t, op=dist.ReduceOp.MIN)
            _global_min_day = f"{int(_day_t.item()):08d}"
            if _prev_min_day == "00000000":
                _prev_min_day = _global_min_day
            elif _global_min_day > _prev_min_day:
                if _pending_day == _global_min_day:
                    _pending_count += 1
                else:
                    _pending_day = _global_min_day
                    _pending_count = 1
                if (
                    _pending_count >= _day_boundary_confirm_steps
                    and _prev_min_day not in _day_boundary_days_seen
                ):
                    _consumed_day = _prev_min_day
                    _day_boundary_days_seen.add(_consumed_day)
                    _day_boundary_save = True
                    print_rank_0(
                        f"[DayBoundary] Day {_consumed_day} fully consumed at step {global_step}. "
                        f"New global_min_day={_global_min_day} "
                        f"(confirmed {_pending_count} steps). Saving checkpoint."
                    )
                    if dist.get_rank() == 0:
                        try:
                            import json as _json
                            _bp = os.path.join(args.output_dir, "day_boundaries.json")
                            _data = {"boundaries": []}
                            if os.path.exists(_bp):
                                with open(_bp) as _bf:
                                    _data = _json.load(_bf)
                            _data.setdefault("boundaries", [])
                            _data["boundaries"].append(
                                {
                                    "day": _consumed_day,
                                    "step": int(global_step),
                                    "new_global_min_day": _global_min_day,
                                    "confirm_steps": int(_pending_count),
                                }
                            )
                            _data["n_boundaries"] = len(_data["boundaries"])
                            _data["latest_track"] = {
                                "step": int(global_step),
                                "global_min_day": _global_min_day,
                                "prev": _prev_min_day,
                            }
                            with open(_bp, "w") as _bf:
                                _json.dump(_data, _bf, indent=2)
                        except Exception as _e:
                            print_rank_0(f"[DayBoundary] failed to write day_boundaries.json: {_e}")
                    _prev_min_day = _global_min_day
                    _pending_day = None
                    _pending_count = 0
            else:
                # Flicker / lag: do not advance; reset pending confirmation.
                _pending_day = None
                _pending_count = 0
            if global_step % args.logging_per_step == 0:
                print_rank_0(
                    f"[DayTrack] step={global_step} local_min_day={batch_min_day} "
                    f"global_min_day={_global_min_day} prev={_prev_min_day} "
                    f"pending={_pending_day}:{_pending_count}"
                )
                if dist.get_rank() == 0:
                    try:
                        import json as _json
                        _bp = os.path.join(args.output_dir, "day_boundaries.json")
                        _data = {"boundaries": [], "n_boundaries": 0}
                        if os.path.exists(_bp):
                            with open(_bp) as _bf:
                                _data = _json.load(_bf)
                        _data["latest_track"] = {
                            "step": int(global_step),
                            "global_min_day": _global_min_day,
                            "prev": _prev_min_day,
                            "pending": f"{_pending_day}:{_pending_count}",
                        }
                        with open(_bp, "w") as _bf:
                            _json.dump(_data, _bf, indent=2)
                    except Exception:
                        pass

            # --- Hard stop at num_training_steps ---
            # Save day-boundary / periodic ckpt first if due, then stop after save.
            hit_max_steps = global_step >= args.num_training_steps
            hit_experiment_stop = (
                args.experiment_stop_after_steps > 0
                and global_step >= args.experiment_stop_after_steps
            )

            # Save checkpoint
            should_save = (
                (global_step % args.save_checkpoint_per_step == 0 and global_step > 0) or
                global_step == 20 or
                global_step == 200 or
                global_step in getattr(args, "_extra_save_steps", set()) or
                _day_boundary_save or
                hit_max_steps or
                hit_experiment_stop
            )
            
            if should_save:
                print_rank_0(f"[Checkpoint] Saving step {global_step}...")
                torch.cuda.synchronize()

                with Timer("save checkpoint"):
                    try:
                        save_model_checkpoint(
                            save_dir=args.output_dir,
                            tag=f"step{global_step}",
                            global_step=global_step,
                            optimizer=optimizer,
                            lr_scheduler=lr_scheduler,
                            dataloader=dataloader if not streaming else None,
                            app_state=app_state.set_call_back(converter.revert),
                            dist_checkpointer=dist_checkpointer
                        )
                    except Exception as e:
                        print_rank_0(f"[Checkpoint] FAILED at step {global_step}: {e}")
                        logger.error(f"Checkpoint save failed: {e}", exc_info=True)
                step_time_tracker.tick(f"save_ckpt*{args.save_checkpoint_per_step}")

                # Persist consumed shards on checkpoint (rank 0 only)
                if streaming and consumed_tracker is not None and dist.get_rank() == 0:
                    consumed_tracker.save(global_step, in_progress=current_file_list)

                # Checkpoint retention: keep most-recent N + Pareto frontier of eval
                # metrics, to bound disk usage on long streaming runs (rank 0 only,
                # after the collective save has completed).
                if dist.get_rank() == 0 and getattr(args, "keep_last_checkpoints", 0) > 0:
                    try:
                        from onerec_llm.training.checkpoint_retention import update_and_prune
                        fresh = (supp_tracker is not None and
                                 getattr(supp_tracker, "latest_metrics_step", None) == global_step)
                        cur_metrics = supp_tracker.latest_metrics if fresh else {}
                        kept, removed = update_and_prune(
                            args.output_dir, global_step, cur_metrics,
                            keep_recent=args.keep_last_checkpoints,
                            max_keep=getattr(args, "max_keep_checkpoints", 0))
                        if removed:
                            print_rank_0(f"[Checkpoint] Retention pruned {len(removed)} "
                                         f"checkpoint(s): {removed}; kept: {kept}")
                    except Exception as e:
                        print_rank_0(f"[Checkpoint] retention pruning skipped (error: {e})")

            if hit_max_steps or hit_experiment_stop:
                print_rank_0(
                    f"[Training] Stop condition reached at step={global_step}; "
                    f"num_training_steps={args.num_training_steps}, "
                    f"experiment_stop_after_steps={args.experiment_stop_after_steps}."
                )
                break
            
            iteration_time_tracker.tick("iteration_time_tracker")
            if torch_profiler:
                torch_profiler.step()
    
    # Save final checkpoint
    save_model_checkpoint(
        save_dir=args.output_dir,
        tag=f"step{global_step}",
        global_step=global_step,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        dataloader=dataloader if not streaming else None,
        app_state=app_state.set_call_back(converter.revert),
        dist_checkpointer=dist_checkpointer
    )


if __name__ == "__main__":
    try:
        train()
    except Exception:
        import traceback
        print(f"[FATAL] rank{dist.get_rank()}: {traceback.format_exc()}", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
