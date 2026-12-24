"""PPO：带价值网络的在线 RL。记号: B = prompt 数，P = prompt 长度，R = 补全长度，T = P + R。

    r: 规则分（长度、think 格式、重复）+ 奖励模型分，只放在每条回复最后一个有效 token 上
    GAE:    δ_t = r_t + γ·V_{t+1} - V_t，A_t = δ_t + γλ·A_{t+1}           (arXiv:1506.02438)
    actor:  mean max(-Â·ρ, -Â·clip(ρ, 1-ε, 1+ε)) + kl_coef · mean KL_ref，ρ = π_θ / π_old
    critic: 0.5 · mean max((V - ret)², (V_clip - ret)²)，ret = A + V_old
Â 是在有效 token 上标准化后的 A。请在 trainer/ 目录下运行。
"""

import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import math
import re
import warnings
import torch
import torch.distributed as dist
import torch.nn.functional as F
from contextlib import nullcontext
from typing import Any, Optional, cast
from jaxtyping import Float, Int
from torch import Tensor
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import RLAIFDataset
from trainer.trainer_utils import (
    Logger,
    is_main_process,
    lm_checkpoint,
    init_distributed_mode,
    setup_seed,
    SkipBatchSampler,
    init_model,
    LMForRewardModel,
    rep_penalty,
    resolve_dtype,
)
from trainer.rollout_engine import create_rollout_engine, RolloutEngine

warnings.filterwarnings("ignore")


# 自定义的Critic模型，继承自MiniMindLM
class CriticModel(MiniMindForCausalLM):
    """价值网络 V(s_t)：MiniMind 主干 + 线性价值头 [H → 1]。

    继承 MiniMindForCausalLM 是为了直接加载语言模型权重（value_head 随机初始化）。
    """

    def __init__(self, params: MiniMindConfig) -> None:
        """在语言模型结构上追加 value_head。"""
        super().__init__(params)
        # lm_head 不参与 forward，仅靠 tie_word_embeddings 与 embed_tokens 共享权重，解绑后 DDP 会报未使用参数
        self.value_head = nn.Linear(params.hidden_size, 1)

    def forward(
        self,
        input_ids: Optional[Int[Tensor, "batch seq"]] = None,
        attention_mask: Optional[Int[Tensor, "batch seq"]] = None,
        **kwargs: Any,
    ) -> Float[Tensor, "batch seq"]:
        """Args:
            input_ids: [B, T]。
            attention_mask: [B, T]，1 = 有效。

        Returns:
            [B, T]，位置 t 是看到前 t+1 个 token 这一状态的价值。

        self.model(...) 的输出已经过最终 RMSNorm，这里又调用了一次 self.model.norm（即归一化两次）。
        MoE 的 aux_loss 在此被丢弃。
        """
        # 使用基础模型获取隐藏状态
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        )
        # NOTE(review): outputs[0] 已经过最终 RMSNorm，这里是第二次归一化（已实测）。修改会影响已训练的 critic。
        hidden_states = self.model.norm(outputs[0])
        # 使用value_head获取价值估计
        values = self.value_head(hidden_states).squeeze(-1)
        return values


def calculate_rewards(
    prompts: list[str], responses: list[str], reward_model: LMForRewardModel
) -> Float[Tensor, " batch"]:
    """给每个 prompt 的一条回复打分（使用模块级 args.device）。

        +0.5 / -0.5     去首尾空白后长度在 / 不在 [20, 800] 字符
        含 "</think>" 时:
            +1.0 / -0.5     第一个 </think> 之前的长度在 / 不在 [20, 300]
            +0.25 / -0.25   </think> 恰好一个 / 多于一个
        - rep_penalty(answer)        ∈ [0, 0.5]
        + reward_model 分数          ∈ [-3, 3]
    answer 是第一个 </think> 之后的部分（没有则为整条回复）。总分不再截断。

    Args:
        prompts: chat template 渲染后的字符串。
        responses: 解码后的回复，与 prompts 一一对应。
        reward_model: 奖励模型。

    Returns:
        [B]，float32。
    """
    rewards = torch.zeros(len(responses), device=args.device)

    with torch.no_grad():
        reward_model_scores = []
        for i, (prompt, response) in enumerate(zip(prompts, responses)):
            # 从渲染后的 prompt 里按 <|im_start|>role … <|im_end|> 抠出历史消息（不匹配 tool 角色）
            pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
            matches = re.findall(pattern, prompt, re.DOTALL)
            messages = [
                {"role": role, "content": content.strip()} for role, content in matches
            ]
            answer = response
            rewards[i] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5
            if "</think>" in response:
                thinking_content, answer_content = response.split("</think>", 1)
                rewards[i] += (
                    1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5
                )
                rewards[i] += 0.25 if response.count("</think>") == 1 else -0.25
                answer = answer_content.strip()
            rewards[i] -= rep_penalty(answer)

            score = reward_model.get_score(messages, answer)
            reward_model_scores.append(score)

        reward_model_scores = torch.tensor(reward_model_scores, device=args.device)
        rewards += reward_model_scores

    return rewards


def ppo_train_epoch(
    epoch: int,
    loader: DataLoader,
    iters: int,
    rollout_engine: RolloutEngine,
    ref_model: torch.nn.Module,
    actor_scheduler: CosineAnnealingLR,
    critic_scheduler: CosineAnnealingLR,
    reward_model: LMForRewardModel,
    start_step: int = 0,
    wandb: Optional[Any] = None,
) -> None:
    """PPO 一个 epoch。每个 batch: 采样 → 打分 → GAE → ppo_update_iters 轮 minibatch 更新。

    依赖模块级 actor_model / critic_model / tokenizer / args / lm_config / autocast_ctx /
    actor_optimizer / critic_optimizer。

    对齐约定: logp_pos[i, j] = prompt_len_i - 1 + j。该位置的 logits 预测第 j 个补全 token，
    该位置的 V 是生成这个 token 之前状态的价值。

    Args:
        loader: 产出 {'prompt': list[str], ...}。
        iters: 本 epoch 总步数（含续训跳过的步）。
        ref_model: 冻结的参考模型，用于 KL 惩罚。
        start_step: 本 epoch 已完成的步数。
        wandb: swanlab 模块或 None。
    """
    actor_model.train()
    critic_model.train()
    grad_accum_step = 0

    for step, batch in enumerate(loader, start=start_step + 1):
        prompts = batch["prompt"]  # list[str], length B
        # 左侧 padding 让各行补全从同一列开始；超长时按 truncation_side='left' 保留末尾
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_seq_len,
            padding_side="left",
        ).to(
            args.device
        )  # input_ids: [B, P], attention_mask: [B, P]

        # 按 temperature=0.8（及 generate 默认 top_p / top_k）采样；old log π 的定义见 RolloutResult
        rollout_result = rollout_engine.rollout(
            prompt_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            num_generations=1,
            max_new_tokens=args.max_gen_len,
            temperature=0.8,
        )
        gen_out = rollout_result.output_ids  # [B, T]
        completion_ids = rollout_result.completion_ids  # [B, R]
        prompt_lens = rollout_result.prompt_lens.to(args.device)
        responses_text = rollout_result.completions
        old_resp_logp = rollout_result.per_token_logps.to(args.device)  # [B, R]
        rewards = calculate_rewards(prompts, responses_text, reward_model)  # [B]

        if args.debug_mode and is_main_process() and step % args.debug_interval == 0:
            for i in range(len(prompts)):
                Logger(f"[DEBUG] step={step}, sample[{i}]")
                Logger("-" * 100)
                Logger(f"{'=' * 30} [DEBUG] sample[{i}] CONTEXT_BEGIN {'=' * 30}")
                Logger(prompts[i])
                Logger(f"{'=' * 31} [DEBUG] sample[{i}] CONTEXT_END {'=' * 31}")
                Logger(
                    f"[DEBUG] prompt_len={prompt_lens[i].item()}, response_len={len(responses_text[i])}"
                )
                Logger(f"{'=' * 28} [DEBUG] sample[{i}] RESPONSE_BEGIN {'=' * 28}")
                Logger(responses_text[i])
                Logger(f"{'=' * 29} [DEBUG] sample[{i}] RESPONSE_END {'=' * 29}")
                Logger(f"[DEBUG] reward={rewards[i].item():.4f}")
                Logger("=" * 100)

        full_mask = (gen_out != tokenizer.pad_token_id).long()  # [B, P+R]
        labels = gen_out[:, 1:].clone()  # [B, P+R-1]
        B = len(prompts)
        resp_labels = completion_ids
        resp_idx = torch.arange(resp_labels.size(1), device=gen_out.device).unsqueeze(
            0
        )  # [1, R]
        logp_pos = (
            prompt_lens.unsqueeze(1) - 1 + resp_idx
        )  # [B, R]，预测第 j 个补全 token 的位置
        resp_pad_mask = rollout_result.completion_mask.to(args.device).bool()
        # 补全段的注意力掩码改用 completion_mask（SGLang 的右侧填充为 0）
        full_mask.scatter_(1, logp_pos + 1, resp_pad_mask.to(full_mask.dtype))
        # 有效长度 = 到第一个 EOS（含）为止；valid_resp 表示至少有一个补全 token
        resp_lengths = resp_pad_mask.sum(dim=1)
        valid_resp = resp_lengths > 0
        eos_mask = resp_labels.eq(tokenizer.eos_token_id) & resp_pad_mask
        has_eos = eos_mask.any(dim=1)
        eos_pos = torch.argmax(eos_mask.int(), dim=1)
        resp_lengths = (
            torch.where(has_eos, eos_pos + 1, resp_lengths).long().clamp(min=1)
        )
        resp_policy_mask = (
            (resp_idx < resp_lengths.unsqueeze(1)) & resp_pad_mask
        ).float()  # [B, R]
        resp_value_mask = resp_policy_mask.clone()

        with (
            torch.no_grad()
        ):  # Rollout阶段只需推理获取old_logp和old_values，切断梯度省显存
            critic_for_rollout = (
                critic_model.module
                if isinstance(critic_model, DistributedDataParallel)
                else critic_model
            )
            # V_old: critic 输出 [B, T] → 取 logp_pos → [B, R]，有效长度之外置 0
            values_seq = critic_for_rollout(input_ids=gen_out, attention_mask=full_mask)
            old_resp_values = values_seq.gather(1, logp_pos) * resp_value_mask

            # log π_ref（同一批补全 token）: [B, R]
            ref_resp_logp = (
                F.log_softmax(
                    ref_model(input_ids=gen_out, attention_mask=full_mask).logits[
                        :, :-1
                    ],
                    dim=-1,
                )
                .gather(2, labels.unsqueeze(-1))
                .squeeze(-1)
                .gather(1, logp_pos)
            )
            # 稀疏奖励 [B, R]：整条回复的分数只给最后一个有效 token
            token_rewards = torch.zeros_like(old_resp_logp)
            last_idx = resp_lengths - 1  # [B]
            token_rewards[
                torch.arange(B, device=args.device)[valid_resp], last_idx[valid_resp]
            ] += rewards[
                valid_resp
            ]  # 末尾加外部奖励

            # GAE 倒序递推: δ_t = r_t + γ·V_{t+1} - V_t，A_t = δ_t + γλ·A_{t+1}
            # 末列取 V_{t+1} = 0；有效长度之外 r、V 全为 0，所以那里 A = 0，回复末尾也不做 bootstrap
            # （因 max_gen_len 截断的回复同样按终止处理）
            gen_len = old_resp_values.size(1)
            lastgaelam = torch.zeros(B, device=args.device)
            advs_rev = []
            for t in reversed(range(gen_len)):
                nv = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0
                delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]
                lastgaelam = delta + args.gamma * args.lam * lastgaelam
                advs_rev.append(lastgaelam)
            advantages = torch.stack(advs_rev[::-1], dim=1)  # [B, R]
            returns = advantages + old_resp_values  # [B, R]

            # 只用有效 token 标准化 A（各卡独立统计），其余位置置 0
            adv_mean = (
                advantages * resp_policy_mask
            ).sum() / resp_policy_mask.sum().clamp(min=1)
            adv_var = (
                (advantages - adv_mean) ** 2 * resp_policy_mask
            ).sum() / resp_policy_mask.sum().clamp(min=1)
            advantages = (
                (advantages - adv_mean) * torch.rsqrt(adv_var + 1e-8) * resp_policy_mask
            )

        # 同一批 rollout 重复用 ppo_update_iters 轮，每轮打乱后按样本切 minibatch
        mb_size = max(1, min(args.mini_batch_size, B))
        stop_ppo = False
        policy_loss_sum = 0.0
        value_loss_sum = 0.0
        kl_sum = 0.0
        kl_ref_sum = 0.0
        clipfrac_sum = 0.0
        aux_loss_sum = 0.0
        log_count = 0
        for ppo_epoch in range(args.ppo_update_iters):
            if stop_ppo:
                break
            b_inds = torch.randperm(B, device=args.device)
            for i in range(0, B, mb_size):
                inds = b_inds[i : i + mb_size]

                mb_values_seq = critic_model(
                    input_ids=gen_out[inds], attention_mask=full_mask[inds]
                )
                mb_resp_values = mb_values_seq.gather(1, logp_pos[inds])

                with autocast_ctx:
                    res = actor_model(
                        input_ids=gen_out[inds], attention_mask=full_mask[inds]
                    )
                    aux_loss = (
                        res.aux_loss
                        if lm_config.use_moe
                        else torch.tensor(0.0, device=args.device)
                    )
                    mb_resp_logp = (
                        F.log_softmax(res.logits[:, :-1], dim=-1)
                        .gather(2, labels[inds].unsqueeze(-1))
                        .squeeze(-1)
                        .gather(1, logp_pos[inds])
                    )

                # log ρ = log π_θ - log π_old: [mb, R]
                log_ratio = mb_resp_logp - old_resp_logp[inds]

                # 可开关的诊断：观察首轮首个 minibatch 的 mb 与 old logp 差异。
                if (
                    args.debug_log_ratio
                    and ppo_epoch == 0
                    and i == 0
                    and is_main_process()
                ):
                    _lr = log_ratio.detach()
                    _m = resp_policy_mask[inds].bool()
                    if _m.any():
                        _lrv = _lr[_m]
                        Logger(
                            f"[DBG log_ratio] step={step} max|lr|={_lrv.abs().max().item():.6e} "
                            f"mean|lr|={_lrv.abs().mean().item():.6e} "
                            f"ratio_max={torch.exp(_lrv).max().item():.6f} "
                            f"ratio_min={torch.exp(_lrv).min().item():.6f} "
                            f"dropout={getattr(lm_config, 'dropout', None)} "
                            f"training={actor_model.training}"
                        )
                # KL(π_old ‖ π_θ) 的二阶近似 E[(log ρ)²] / 2
                approx_kl = (
                    0.5 * (log_ratio**2) * resp_policy_mask[inds]
                ).sum() / resp_policy_mask[inds].sum().clamp(min=1)

                # 同步各卡的 approx_kl，防止某卡 break 而其它卡继续导致 DDP 死锁
                approx_kl_val = approx_kl.detach().clone()
                if dist.is_initialized():
                    dist.all_reduce(approx_kl_val, op=dist.ReduceOp.AVG)

                # 超过阈值时，从当前 minibatch 起本轮的 loss 都乘 0，之后不再开新一轮
                if approx_kl_val > args.early_stop_kl:
                    stop_ppo = True

                # ρ = π_θ / π_old；clipfrac = 有效 token 中 |ρ - 1| > ε 的比例
                ratio = torch.exp(log_ratio)
                clipfrac = (
                    ((ratio - 1.0).abs() > args.clip_epsilon).float()
                    * resp_policy_mask[inds]
                ).sum() / resp_policy_mask[inds].sum().clamp(min=1)
                # 逐 token KL 估计 u - log u - 1（u = π_ref / π_θ），恒 ≥ 0；样本来自 π_θ 时期望为 KL(π_θ‖π_ref)
                # （DeepSeekMath, arXiv:2402.03300, 式 4；这里样本来自 π_old）
                kl_ref_penalty = (
                    (
                        torch.exp(ref_resp_logp[inds] - mb_resp_logp)
                        - (ref_resp_logp[inds] - mb_resp_logp)
                        - 1.0
                    )
                    * resp_policy_mask[inds]
                ).sum() / resp_policy_mask[inds].sum().clamp(min=1)
                # max(-Âρ, -Â·clip(ρ)) = -min(Âρ, Â·clip(ρ))；对有效 token 取均值后加 kl_coef · KL_ref
                policy_loss = (
                    torch.max(
                        -advantages[inds] * ratio,
                        -advantages[inds]
                        * torch.clamp(
                            ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon
                        ),
                    )
                    * resp_policy_mask[inds]
                ).sum() / resp_policy_mask[inds].sum().clamp(
                    min=1
                ) + args.kl_coef * kl_ref_penalty
                # 价值裁剪: V_clip = clamp(V, V_old ± cliprange_value)，取两种平方误差中较大者
                value_loss = (
                    0.5
                    * (
                        torch.max(
                            (mb_resp_values - returns[inds]) ** 2,
                            (
                                torch.clamp(
                                    mb_resp_values,
                                    old_resp_values[inds] - args.cliprange_value,
                                    old_resp_values[inds] + args.cliprange_value,
                                )
                                - returns[inds]
                            )
                            ** 2,
                        )
                        * resp_value_mask[inds]
                    ).sum()
                    / resp_value_mask[inds].sum().clamp(min=1)
                )

                kl = approx_kl_val
                kl_ref = kl_ref_penalty.detach()

                # 早停时必须保证 forward-backward 闭环，故只截断 loss 不中断 DDP 通信
                # NOTE(review): 乘 0 得到全零梯度而非 None，随后的 AdamW 仍按动量和权重衰减更新参数，
                #              所以早停并没有冻结模型（AdamW 行为已实测）。
                if stop_ppo:
                    loss = (policy_loss + args.vf_coef * value_loss + aux_loss) * 0.0
                else:
                    loss = (
                        policy_loss + args.vf_coef * value_loss + aux_loss
                    ) / args.accumulation_steps

                # NOTE(review): 这里不用 GradScaler；--dtype float16 时没有 loss scaling，梯度可能下溢（未实测）。
                loss.backward()

                policy_loss_sum += policy_loss.item()
                value_loss_sum += value_loss.item()
                kl_sum += kl.item()
                kl_ref_sum += kl_ref.item()
                clipfrac_sum += clipfrac.item()
                aux_loss_sum += aux_loss.item()
                log_count += 1

                grad_accum_step += 1

                # actor、critic 的梯度各自裁剪、各自更新，scheduler 按优化器步推进
                if grad_accum_step % args.accumulation_steps == 0:
                    clip_grad_norm_(actor_model.parameters(), args.grad_clip)
                    clip_grad_norm_(critic_model.parameters(), args.grad_clip)
                    actor_optimizer.step()
                    critic_optimizer.step()
                    actor_scheduler.step()
                    critic_scheduler.step()
                    actor_optimizer.zero_grad()
                    critic_optimizer.zero_grad()

        # batch 末尾把没凑满的梯度也更新掉；计数器不清零，之后的累积边界不随之重置
        if grad_accum_step % args.accumulation_steps != 0:
            clip_grad_norm_(actor_model.parameters(), args.grad_clip)
            clip_grad_norm_(critic_model.parameters(), args.grad_clip)
            actor_optimizer.step()
            critic_optimizer.step()
            actor_scheduler.step()
            critic_scheduler.step()
            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()

        # 训练过程中 SGLang 引擎只在这里同步权重；Torch 引擎持有模型引用，采样总是用最新权重
        if step % args.save_interval == 0 or step == iters:
            rollout_engine.update_policy(actor_model)

        if is_main_process():
            critic_loss_val = value_loss_sum / max(log_count, 1)
            reward_val = rewards.mean().item()
            approx_kl_val = kl_sum / max(log_count, 1)
            kl_ref_val = kl_ref_sum / max(log_count, 1)
            clipfrac_val = clipfrac_sum / max(log_count, 1)
            avg_len_val = resp_lengths.float().mean().item()
            actor_lr, critic_lr = (
                actor_optimizer.param_groups[0]["lr"],
                critic_optimizer.param_groups[0]["lr"],
            )

            if wandb is not None:
                wandb.log(
                    {
                        "reward": reward_val,
                        "kl_ref": kl_ref_val,
                        "approx_kl": approx_kl_val,
                        "clipfrac": clipfrac_val,
                        "critic_loss": critic_loss_val,
                        "avg_response_len": avg_len_val,
                        "actor_lr": actor_lr,
                        "critic_lr": critic_lr,
                    }
                )

            Logger(
                f"Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), "
                f"Reward: {reward_val:.4f}, KL_ref: {kl_ref_val:.4f}, Approx KL: {approx_kl_val:.4f}, "
                f"ClipFrac: {clipfrac_val:.4f}, Critic Loss: {critic_loss_val:.4f}, "
                f"Avg Response Len: {avg_len_val:.2f}, Actor LR: {actor_lr:.8f}, Critic LR: {critic_lr:.8f}"
            )

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            actor_model.eval()
            moe_suffix = "_moe" if lm_config.use_moe else ""
            ckp = f"{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth"
            raw_actor = (
                actor_model.module
                if isinstance(actor_model, DistributedDataParallel)
                else actor_model
            )
            raw_actor = getattr(raw_actor, "_orig_mod", raw_actor)
            actor_state = raw_actor.state_dict()
            torch.save({k: v.half().cpu() for k, v in actor_state.items()}, ckp)

            # 使用 lm_checkpoint 保存完整状态（包括 critic）
            lm_checkpoint(
                lm_config,
                weight=args.save_weight,
                model=actor_model,
                optimizer=actor_optimizer,
                epoch=epoch,
                step=step,
                wandb=wandb,
                save_dir="../checkpoints",
                scheduler=actor_scheduler,
                critic_model=critic_model,
                critic_optimizer=critic_optimizer,
                critic_scheduler=critic_scheduler,
            )
            actor_model.train()
            del actor_state

        del (
            enc,
            gen_out,
            completion_ids,
            responses_text,
            rewards,
            full_mask,
            values_seq,
            advantages,
        )
        del (
            labels,
            resp_labels,
            resp_idx,
            resp_pad_mask,
            valid_resp,
            eos_mask,
            has_eos,
            eos_pos,
            resp_lengths,
            resp_policy_mask,
            resp_value_mask,
            old_resp_logp,
            ref_resp_logp,
        )
        del (
            kl,
            kl_ref,
            policy_loss,
            value_loss,
            loss,
            token_rewards,
            returns,
            old_resp_values,
            prompt_lens,
            logp_pos,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MiniMind PPO (Proximal Policy Optimization)"
    )
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument(
        "--save_weight", default="ppo_actor", type=str, help="保存权重的前缀名"
    )
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=3e-7, help="Actor学习率")
    parser.add_argument(
        "--critic_learning_rate", type=float, default=5e-7, help="Critic学习率"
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
    parser.add_argument("--log_interval", type=int, default=1, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=10, help="模型保存间隔")
    parser.add_argument("--hidden_size", default=768, type=int, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", default=8, type=int, help="隐藏层数量")
    parser.add_argument(
        "--use_moe",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否使用MoE架构（0=否，1=是）",
    )
    parser.add_argument("--max_seq_len", default=768, type=int, help="Prompt最大长度")
    parser.add_argument("--max_gen_len", type=int, default=1024, help="生成的最大长度")
    parser.add_argument(
        "--data_path", type=str, default="../dataset/rlaif.jsonl", help="RLAIF数据路径"
    )
    parser.add_argument("--clip_epsilon", type=float, default=0.2, help="PPO裁剪参数")
    parser.add_argument("--vf_coef", type=float, default=0.5, help="Value function系数")
    parser.add_argument("--kl_coef", type=float, default=0.02, help="KL散度惩罚系数")
    parser.add_argument("--gamma", type=float, default=1.0, help="GAE折扣因子")
    parser.add_argument("--lam", type=float, default=0.95, help="GAE lambda参数")
    parser.add_argument(
        "--cliprange_value", type=float, default=0.2, help="Value function裁剪范围"
    )
    parser.add_argument(
        "--ppo_update_iters", type=int, default=2, help="同一批rollout重复更新次数"
    )
    parser.add_argument(
        "--early_stop_kl", type=float, default=0.25, help="PPO early stop 的 KL 阈值"
    )
    parser.add_argument(
        "--mini_batch_size", type=int, default=2, help="PPO每次更新的minibatch大小"
    )
    parser.add_argument(
        "--from_weight", default="full_sft", type=str, help="基于哪个权重训练"
    )
    parser.add_argument(
        "--reward_model_path",
        type=str,
        default="../../internlm2-1_8b-reward",
        help="Reward模型路径",
    )
    parser.add_argument(
        "--from_resume",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否自动检测&续训（0=否，1=是）",
    )
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument(
        "--wandb_project", type=str, default="MiniMind-PPO", help="wandb项目名"
    )
    parser.add_argument(
        "--use_compile",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否使用torch.compile加速（0=否，1=是）",
    )
    parser.add_argument(
        "--debug_mode", action="store_true", help="是否打印训练调试采样"
    )
    parser.add_argument(
        "--debug_interval",
        type=int,
        default=20,
        help="debug模式下每隔多少step打印一次采样",
    )
    parser.add_argument(
        "--debug_log_ratio",
        action="store_true",
        help="打印首轮首个minibatch的log_ratio差异量级，用于核查ratio≈1是否成立",
    )
    parser.add_argument(
        "--thinking_ratio",
        type=float,
        default=0.9,
        help="按概率开启thinking（0.0~1.0）",
    )
    parser.add_argument(
        "--rollout_engine",
        type=str,
        default="torch",
        choices=["torch", "sglang"],
        help="rollout引擎类型",
    )
    parser.add_argument(
        "--sglang_base_url",
        type=str,
        default="http://localhost:8998",
        help="SGLang服务器URL",
    )
    parser.add_argument(
        "--sglang_model_path", type=str, default="../model", help="SGLang tokenizer路径"
    )
    parser.add_argument(
        "--sglang_shared_path",
        type=str,
        default="./sglang_ckpt_ppo",
        help="SGLang共享存储路径",
    )
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=bool(args.use_moe),
    )
    ckp_data = (
        lm_checkpoint(lm_config, weight=args.save_weight, save_dir="../checkpoints")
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
        wandb_run_name = f"MiniMind-PPO-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(
            project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume
        )

    # ========== 5. 初始化模型和数据 ==========
    base_weight = args.from_weight
    # Actor模型
    actor_model: torch.nn.Module  # 之后会被 torch.compile / DDP 包装替换
    actor_model, tokenizer = init_model(lm_config, base_weight, device=args.device)
    tokenizer.truncation_side = (
        "left"  # 与 GRPO 一致，超长时保留最近的提问和 assistant 生成前缀
    )
    ref_model, _ = init_model(lm_config, base_weight, device=args.device)
    ref_model = ref_model.eval().requires_grad_(False)
    moe_suffix = "_moe" if lm_config.use_moe else ""
    ckp = f"{args.save_dir}/{base_weight}_{lm_config.hidden_size}{moe_suffix}.pth"
    # NOTE(review): 这里无条件读取权重文件，--from_weight none 时会找不到文件（init_model 会跳过，这里不会）。
    state_dict = torch.load(ckp, map_location=args.device)
    critic_model: torch.nn.Module
    critic_model = CriticModel(lm_config)
    # 用语言模型权重初始化 critic 主干，value_head 保持随机初始化
    critic_model.load_state_dict(state_dict, strict=False)
    critic_model = critic_model.to(args.device)
    reward_model = LMForRewardModel(
        args.reward_model_path, device=args.device, dtype=torch.float16
    )
    # Rollout引擎
    rollout_engine = create_rollout_engine(
        engine_type=args.rollout_engine,
        policy_model=actor_model,
        tokenizer=tokenizer,
        device=args.device,
        autocast_ctx=autocast_ctx,
        sglang_base_url=args.sglang_base_url,
        sglang_model_path=args.sglang_model_path,
        sglang_shared_path=args.sglang_shared_path,
    )
    train_ds = RLAIFDataset(
        args.data_path,
        tokenizer,
        max_length=(args.max_seq_len + args.max_gen_len),
        thinking_ratio=args.thinking_ratio,
    )
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    actor_optimizer = optim.AdamW(actor_model.parameters(), lr=args.learning_rate)
    critic_optimizer = optim.AdamW(
        critic_model.parameters(), lr=args.critic_learning_rate
    )
    loader_for_count = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=train_sampler
    )
    iters = len(loader_for_count)
    # NOTE(review): accumulation_steps > 1 时，batch 末尾 flush 的额外步没有计入总步数，实际步数超过 T_max，
    #              余弦调度会在降到最低后又升回初始学习率（已实测）。默认值 1 不受影响。
    mb_factor = max(1, math.ceil(args.batch_size / args.mini_batch_size))
    total_optimizer_steps = math.ceil(
        iters
        * args.epochs
        * args.ppo_update_iters
        * mb_factor
        / args.accumulation_steps
    )
    actor_scheduler = CosineAnnealingLR(
        actor_optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10
    )
    critic_scheduler = CosineAnnealingLR(
        critic_optimizer,
        T_max=total_optimizer_steps,
        eta_min=args.critic_learning_rate / 10,
    )

    start_epoch, start_step = 0, 0
    if ckp_data:
        actor_model.load_state_dict(ckp_data["model"])
        critic_model.load_state_dict(ckp_data["critic_model"])
        actor_optimizer.load_state_dict(ckp_data["optimizer"])
        critic_optimizer.load_state_dict(ckp_data["critic_optimizer"])
        actor_scheduler.load_state_dict(ckp_data["scheduler"])
        critic_scheduler.load_state_dict(ckp_data["critic_scheduler"])
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)

    # ========== 7. 编译和分布式包装 ==========
    if args.use_compile == 1:
        actor_model = cast(torch.nn.Module, torch.compile(actor_model))
        Logger("torch.compile enabled")
    if dist.is_initialized():
        # freqs_cos/freqs_sin 各 rank 由 config 确定性算出，默认每步广播一次纯属浪费
        actor_model = DistributedDataParallel(
            actor_model, device_ids=[local_rank], broadcast_buffers=False
        )
        critic_model = DistributedDataParallel(
            critic_model, device_ids=[local_rank], broadcast_buffers=False
        )
    rollout_engine.update_policy(actor_model)

    # ========== 8. 开始训练 ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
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
            ppo_train_epoch(
                epoch,
                loader,
                len(loader) + skip,
                rollout_engine,
                ref_model,
                actor_scheduler,
                critic_scheduler,
                reward_model,
                start_step,
                wandb,
            )
        else:
            ppo_train_epoch(
                epoch,
                loader,
                len(loader),
                rollout_engine,
                ref_model,
                actor_scheduler,
                critic_scheduler,
                reward_model,
                0,
                wandb,
            )

    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
