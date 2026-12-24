"""知识蒸馏：冻结教师，训练学生同时拟合标签和教师分布。

    L = α · (CE + aux_student) + (1 - α) · T² · KL(p_teacher || q_student)
    p = softmax(z_teacher / T)，q = softmax(z_student / T)
两项都只在 labels != -100（assistant 回复）的位置计算。参见 Hinton et al., arXiv:1503.02531, §2。
请在 trainer/ 目录下运行。
"""

import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.nn.functional as F
import torch.distributed as dist
from contextlib import nullcontext
from typing import Any, Optional, cast
from jaxtyping import Float
from torch import Tensor
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import (
    get_lr,
    Logger,
    is_main_process,
    lm_checkpoint,
    init_distributed_mode,
    setup_seed,
    init_model,
    SkipBatchSampler,
    resolve_dtype,
)

warnings.filterwarnings("ignore")


def distillation_loss(
    student_logits: Float[Tensor, "tokens vocab"],
    teacher_logits: Float[Tensor, "tokens vocab"],
    temperature: float = 1.0,
    reduction: str = "batchmean",
) -> Float[Tensor, "..."]:
    """温度蒸馏损失 T² · KL(p || q)。

        p = softmax(z_t / T)（无梯度），q = softmax(z_s / T)
        reduction='batchmean': (1/n) Σ_n Σ_v p_nv · (log p_nv - log q_nv)，n = 第 0 维大小
    对学生 logits 的梯度是 T · (q - p) / n；乘 T² 是为了让梯度量级不随 T 按 1/T² 缩小（Hinton et al. §2）。

    Args:
        student_logits: [n, V]，n = 有效 token 数。
        teacher_logits: [n, V]，与学生同词表。
        temperature: T。
        reduction: 传给 F.kl_div。只有输入是二维时 'batchmean' 才等于按 token 平均。

    Returns:
        'batchmean' 时为标量；n = 0 时返回与计算图相连的 0。
    """
    if student_logits.size(0) == 0 and reduction == "batchmean":
        return student_logits.sum() * 0.0
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()

    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)

    kl = F.kl_div(student_log_probs, teacher_probs, reduction=reduction)
    return (temperature**2) * kl


def train_epoch(
    epoch: int,
    loader: DataLoader,
    iters: int,
    teacher_model: Optional[torch.nn.Module],
    lm_config_student: MiniMindConfig,
    start_step: int = 0,
    wandb: Optional[Any] = None,
    alpha: float = 0.0,
    temperature: float = 1.0,
) -> None:
    """蒸馏训练一个 epoch。

    依赖模块级 args / model / optimizer / scaler / autocast_ctx。

        loss = (alpha · ce + (1 - alpha) · distill) / accumulation_steps
        ce = 有效位置交叉熵之和 / (有效位置数 + 1e-8)，学生为 MoE 时再加 aux
        （aux 因此也乘了 alpha，alpha = 0 时不起作用）

    Args:
        teacher_model: 冻结的教师；None 时 distill 恒为 0。
        alpha: 硬标签损失权重。
        temperature: 蒸馏温度 T。
        其余参数含义同监督训练（iters 为本 epoch 总步数，start_step 为已完成步数）。
    """
    start_time = time.time()

    if teacher_model is not None:
        teacher_model.eval()
        teacher_model.requires_grad_(False)

    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        loss_mask = (
            labels[..., 1:] != -100
        ).float()  # [B, T-1]，1 = 被预测的 token 属于 assistant 回复
        lr = get_lr(
            epoch * iters + step,
            args.epochs * iters,
            args.learning_rate,
            args.warmup_ratio,
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # 前向传播（学生模型）
        with autocast_ctx:
            res = model(input_ids)
            student_logits = res.logits[
                ..., :-1, :
            ].contiguous()  # [B, T-1, V]，位置 t 预测第 t+1 个 token

        # 教师模型前向传播（只在eval & no_grad）
        if teacher_model is not None:
            with torch.no_grad():
                # 不在 autocast 内，按教师参数精度前向；教师词表更大时截到学生词表大小（softmax 在截断后的词表上归一化）
                teacher_logits = (
                    teacher_model(input_ids).logits[..., :-1, :].contiguous()
                )
                vocab_size_student = student_logits.size(-1)
                teacher_logits = teacher_logits[..., :vocab_size_student]

        # ========== 计算损失 ==========
        # 1) Ground-Truth CE Loss
        shift_labels = labels[..., 1:].contiguous()
        loss_mask_flat = loss_mask.view(-1)  # [B·(T-1)]
        ce_loss = F.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        )
        # reduction='none' 给出逐 token CE（忽略位为 0），再对有效位置求平均
        ce_loss_raw = torch.sum(ce_loss * loss_mask_flat) / (
            loss_mask_flat.sum() + 1e-8
        )
        # NOTE(review): aux 并进 CE 后也乘了 alpha；alpha = 0 时 MoE 学生完全没有负载均衡约束。
        if lm_config_student.use_moe:
            ce_loss = ce_loss_raw + res.aux_loss
        else:
            ce_loss = ce_loss_raw

        # 2) Distillation Loss
        if teacher_model is not None:
            distill_loss = distillation_loss(
                # 布尔索引后两者都是 [n, V]，n = Σ loss_mask
                student_logits.view(-1, student_logits.size(-1))[loss_mask_flat == 1],
                teacher_logits.view(-1, teacher_logits.size(-1))[loss_mask_flat == 1],
                temperature=temperature,
            )
        else:
            distill_loss = torch.tensor(0.0, device=args.device)

        # 3) 总损失 = alpha * CE + (1-alpha) * Distill
        loss = (alpha * ce_loss + (1 - alpha) * distill_loss) / args.accumulation_steps

        # GradScaler 只在 float16 时启用；bfloat16 / CPU 下 scale、unscale_、update 都是空操作
        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0 or step == iters:
            scaler.unscale_(optimizer)
            # g ← g · min(1, grad_clip / (||g||₂ + 1e-6))，范数在所有参与的参数上联合计算
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_ce_loss = ce_loss_raw.item()
            current_aux_loss = res.aux_loss.item() if lm_config_student.use_moe else 0.0
            current_lr = optimizer.param_groups[-1]["lr"]
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60

            Logger(
                f"Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, ce: {current_ce_loss:.4f}, aux_loss: {current_aux_loss:.4f}, distill: {distill_loss.item():.4f}, learning_rate: {current_lr:.8f}, epoch_time: {eta_min:.3f}min"
            )

            if wandb:
                wandb.log(
                    {
                        "loss": current_loss,
                        "ce_loss": current_ce_loss,
                        "aux_loss": current_aux_loss,
                        "distill_loss": (
                            distill_loss.item() if teacher_model is not None else 0.0
                        ),
                        "learning_rate": current_lr,
                        "epoch_time": eta_min,
                    }
                )

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = "_moe" if lm_config_student.use_moe else ""
            ckp = f"{args.save_dir}/{args.save_weight}_{lm_config_student.hidden_size}{moe_suffix}.pth"
            raw_model = (
                model.module if isinstance(model, DistributedDataParallel) else model
            )
            raw_model = getattr(raw_model, "_orig_mod", raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(
                lm_config_student,
                weight=args.save_weight,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                step=step,
                wandb=wandb,
                save_dir="../checkpoints",
            )
            model.train()
            del state_dict

        del (
            input_ids,
            labels,
            loss_mask,
            res,
            student_logits,
            ce_loss,
            distill_loss,
            loss,
        )


if __name__ == "__main__":
    # 模拟用moe模型蒸馏dense模型，也可以用更大teacher_hidden_size模型蒸馏更小student_hidden_size的
    parser = argparse.ArgumentParser(description="MiniMind Knowledge Distillation")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument(
        "--save_weight", default="full_dist", type=str, help="保存权重的前缀名"
    )
    parser.add_argument("--epochs", type=int, default=6, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="初始学习率")
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.0,
        help="线性warmup占总步数比例，0为关闭",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="训练设备",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0 if os.name == "nt" else 8,
        help="数据加载线程数",
    )
    parser.add_argument(
        "--accumulation_steps", type=int, default=1, help="梯度累积步数"
    )
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=100, help="模型保存间隔")
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=340,
        help="训练的最大截断长度（中文1token≈1.5~1.7字符）",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="../dataset/sft_t2t_mini.jsonl",
        help="训练数据路径",
    )
    parser.add_argument(
        "--student_hidden_size", default=768, type=int, help="学生模型隐藏层维度"
    )
    parser.add_argument(
        "--student_num_layers", default=8, type=int, help="学生模型隐藏层数量"
    )
    parser.add_argument(
        "--teacher_hidden_size", default=768, type=int, help="教师模型隐藏层维度"
    )
    parser.add_argument(
        "--teacher_num_layers", default=8, type=int, help="教师模型隐藏层数量"
    )
    parser.add_argument(
        "--student_use_moe",
        default=0,
        type=int,
        choices=[0, 1],
        help="学生模型是否使用MoE（0=否，1=是）",
    )
    parser.add_argument(
        "--teacher_use_moe",
        default=1,
        type=int,
        choices=[0, 1],
        help="教师模型是否使用MoE（0=否，1=是）",
    )
    parser.add_argument(
        "--from_student_weight",
        default="full_sft",
        type=str,
        help="学生模型基于哪个权重",
    )
    parser.add_argument(
        "--from_teacher_weight",
        default="full_sft",
        type=str,
        help="教师模型基于哪个权重",
    )
    parser.add_argument(
        "--from_resume",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否自动检测&续训（0=否，1=是）",
    )
    parser.add_argument(
        "--alpha",
        default=0.5,
        type=float,
        help="CE损失权重，总损失=alpha*CE+(1-alpha)*KL",
    )
    parser.add_argument(
        "--temperature", default=1.5, type=float, help="蒸馏温度（推荐范围1.0-2.0）"
    )
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument(
        "--wandb_project", type=str, default="MiniMind-Distillation", help="wandb项目名"
    )
    parser.add_argument(
        "--use_compile",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否使用torch.compile加速（0=否，1=是）",
    )
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config_student = MiniMindConfig(
        hidden_size=args.student_hidden_size,
        num_hidden_layers=args.student_num_layers,
        use_moe=bool(args.student_use_moe),
    )
    lm_config_teacher = MiniMindConfig(
        hidden_size=args.teacher_hidden_size,
        num_hidden_layers=args.teacher_num_layers,
        use_moe=bool(args.teacher_use_moe),
    )
    ckp_data = (
        lm_checkpoint(
            lm_config_student, weight=args.save_weight, save_dir="../checkpoints"
        )
        if args.from_resume == 1
        else None
    )

    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = (
        nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    )

    # ========== 4. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb

        wandb_id = ckp_data.get("wandb_id") if ckp_data else None
        resume = "must" if wandb_id else None
        wandb_run_name = f"MiniMind-Distill-S{args.student_hidden_size}T{args.teacher_hidden_size}-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(
            project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume
        )

    # ========== 5. 定义学生和教师模型 ==========
    model: torch.nn.Module  # 之后会被 torch.compile / DDP 包装替换
    model, tokenizer = init_model(
        lm_config_student, args.from_student_weight, device=args.device
    )
    Logger(
        f"学生模型总参数量：{sum(p.numel() for p in model.parameters()) / 1e6:.3f} M"
    )
    teacher_model, _ = init_model(
        lm_config_teacher, args.from_teacher_weight, device=args.device
    )
    teacher_model.eval()
    teacher_model.requires_grad_(False)
    Logger(
        f"教师模型总参数量：{sum(p.numel() for p in teacher_model.parameters()) / 1e6:.3f} M"
    )
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == "float16"))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data["model"])
        optimizer.load_state_dict(ckp_data["optimizer"])
        if ckp_data.get("scaler"):
            scaler.load_state_dict(ckp_data["scaler"])
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)

    # ========== 7. 编译和分布式包装 ==========
    if args.use_compile == 1:
        model = cast(torch.nn.Module, torch.compile(model))
        Logger("torch.compile enabled")
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])

    # ========== 8. 开始训练 ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        # 每个 epoch 用固定种子生成样本顺序（非 DDP）；DDP 时顺序由 DistributedSampler.set_epoch 决定
        setup_seed(42 + epoch)
        indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(
            train_sampler or indices, args.batch_size, skip
        )
        loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        if skip > 0:
            Logger(
                f"Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始"
            )
            train_epoch(
                epoch,
                loader,
                len(loader) + skip,
                teacher_model,
                lm_config_student,
                start_step,
                wandb,
                args.alpha,
                args.temperature,
            )
        else:
            train_epoch(
                epoch,
                loader,
                len(loader),
                teacher_model,
                lm_config_student,
                0,
                wandb,
                args.alpha,
                args.temperature,
            )

    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
