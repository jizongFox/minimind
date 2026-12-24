"""
# 如果使用sglang加速，需通过以下命令首先启动（transformers格式）模型：
python -m sglang.launch_server --model-path ./minimind-3 --attention-backend triton --host 0.0.0.0 --port 8998

在线 RL 的采样引擎。记号: B = prompt 数，G = num_generations，rows = B·G，P = prompt 长度，
C = 本批补全长度（≤ max_new_tokens），total = 整段长度。同一 prompt 的 G 行相邻排列。
"""

import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import requests
import torch
import torch.distributed as dist
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass
from typing import ContextManager, List, Optional, Sequence, Tuple
from torch import Tensor
from jaxtyping import Float, Int, Num
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer, PreTrainedTokenizerBase


# ===== 计算每个 token 的 logprob =====
def compute_per_token_logps(
    model: torch.nn.Module,
    input_ids: Int[Tensor, "rows seq"],
    n_keep: int,
    attention_mask: Optional[Int[Tensor, "rows seq"]] = None,
) -> Float[Tensor, "rows n_keep"]:
    """最后 n_keep 个 token 在模型下的条件对数概率:

        out[i, j] = log softmax(logits[i, seq - n_keep - 1 + j])[input_ids[i, seq - n_keep + j]]

    即温度 1、不做 top-k / top-p 的 log π。逐行做 log_softmax 以降低峰值显存。
    函数内不开 no_grad / autocast，梯度和精度由调用方决定。

    Args:
        model: 支持 logits_to_keep 参数的因果语言模型（可带 DDP 包装）。
        input_ids: [rows, seq]。
        n_keep: 需要 n_keep < seq；≤ 0 时返回 [rows, 0] 的 float32。
        attention_mask: [rows, seq]，可选。

    Returns:
        [rows, n_keep]。目标是 padding 的位置数值无意义，由调用方 mask。
    """
    if n_keep <= 0:
        return input_ids.new_empty((input_ids.size(0), 0), dtype=torch.float32)
    unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
    input_ids = (
        input_ids.detach().clone() if input_ids.is_inference() else input_ids
    )  # inference tensor 不能直接进带梯度的前向
    logits = unwrapped(
        input_ids, attention_mask=attention_mask, logits_to_keep=n_keep + 1
    ).logits[
        :, :-1, :
    ]  # [rows, n_keep, V]
    per_token_logps = []
    for logits_row, ids_row in zip(logits, input_ids[:, -n_keep:]):
        ids_row = ids_row.detach().clone() if ids_row.is_inference() else ids_row
        per_token_logps.append(
            torch.gather(
                logits_row.log_softmax(dim=-1), 1, ids_row.unsqueeze(1)
            ).squeeze(
                1
            )  # [n_keep]
        )
    return torch.stack(per_token_logps)


# ===== Rollout 结果 =====
@dataclass
class RolloutResult:
    """一次 rollout 的结果。第 i 行的补全从 output_ids 的第 prompt_lens[i] 列开始。

    Attributes:
        output_ids: [rows, total]，prompt + 补全。Torch 引擎保留 prompt 的左侧 padding（各行补全起点
            相同）；SGLang 引擎去掉左侧 padding、在右侧补齐（起点逐行不同）。
        completion_ids: [rows, C]。提前结束的行在右侧补 EOS（Torch）或 pad（SGLang）。
        per_token_logps: [rows, C]，补全各 token 的 log π，作为 RL 的 old log-prob。
            Torch 引擎用 T = 1 的模型分布重算，不是带 temperature / top-k / top-p 的实际采样分布；
            SGLang 引擎取服务端返回值，缺失的填 0。
        completions: 长度 rows 的解码文本（跳过 special token）。
        prompt_lens: [rows]，补全在 output_ids 中的起始列。
        completion_mask: [rows, C]。Torch 引擎全 1（含 EOS 之后的填充），SGLang 只在实际生成处为 1。
    """

    output_ids: Int[Tensor, "rows total"]
    completion_ids: Int[Tensor, "rows gen"]
    per_token_logps: Float[Tensor, "rows gen"]
    completions: List[str]
    prompt_lens: Int[Tensor, " rows"]
    completion_mask: Int[Tensor, "rows gen"]


# ===== Rollout 引擎抽象基类 =====
class RolloutEngine(ABC):
    """采样引擎接口：对左侧 padding 的 prompt 采样补全，并在训练中同步策略权重。"""

    tokenizer = None

    @abstractmethod
    def rollout(
        self,
        prompt_ids: Int[Tensor, "batch prompt"],
        attention_mask: Int[Tensor, "batch prompt"],
        num_generations: int,
        max_new_tokens: int,
        temperature: float = 0.8,
    ) -> RolloutResult:
        """每个 prompt 采样 num_generations 条补全，返回的行按 prompt 分组。"""
        pass

    @abstractmethod
    def update_policy(self, model: torch.nn.Module) -> Optional[bool]:
        """让后续 rollout 使用 model 的当前权重。"""
        pass


# ===== PyTorch 原生推理引擎 =====
class TorchRolloutEngine(RolloutEngine):
    """直接用训练进程内的 policy 模型 generate。"""

    def __init__(
        self,
        policy_model: torch.nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        device: str = "cuda",
        autocast_ctx: Optional[ContextManager] = None,
    ) -> None:
        """policy_model 按引用持有，训练更新立即可见；device 目前未使用。"""
        self.policy_model = policy_model
        self.tokenizer = tokenizer
        self.device = device
        self.autocast_ctx = autocast_ctx

    def rollout(
        self,
        prompt_ids: Int[Tensor, "batch prompt"],
        attention_mask: Int[Tensor, "batch prompt"],
        num_generations: int,
        max_new_tokens: int,
        temperature: float = 0.8,
    ) -> RolloutResult:
        """采样参数为传入的 temperature 加 model.generate 的默认 top_p / top_k（MiniMind: 0.85 / 50）。

        不切换 train / eval 模式。返回字段含义见 RolloutResult。
        """
        model = (
            self.policy_model.module
            if isinstance(self.policy_model, DistributedDataParallel)
            else self.policy_model
        )
        ctx = self.autocast_ctx if self.autocast_ctx else nullcontext()
        with torch.no_grad(), ctx:
            output_ids = model.generate(
                input_ids=prompt_ids.repeat_interleave(
                    num_generations, dim=0
                ),  # [rows, P]，行 i·G+j 对应 prompt i
                attention_mask=attention_mask.repeat_interleave(num_generations, dim=0),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                num_return_sequences=1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            ).clone()  # [B*num_gen, P+R]
            prompt_len = prompt_ids.size(1)
            completion_ids = output_ids[:, prompt_len:]  # [B*num_gen, R]
            # [rows, P+C]：prompt 部分沿用 padding 掩码，补全部分全 1
            full_mask = torch.cat(
                [
                    attention_mask.repeat_interleave(num_generations, dim=0),
                    attention_mask.new_ones(output_ids.size(0), completion_ids.size(1)),
                ],
                dim=1,
            )
            per_token_logps = compute_per_token_logps(
                self.policy_model,
                output_ids,
                completion_ids.size(1),
                attention_mask=full_mask,
            )  # [rows, C]
        completions = self.tokenizer.batch_decode(
            completion_ids, skip_special_tokens=True
        )
        return RolloutResult(
            output_ids,
            completion_ids,
            per_token_logps,
            completions,
            prompt_ids.new_full((output_ids.size(0),), prompt_len),
            attention_mask.new_ones(output_ids.size(0), completion_ids.size(1)),
        )

    def update_policy(self, model: torch.nn.Module) -> None:
        """只替换模型引用。"""
        self.policy_model = model


# ===== SGLang HTTP API 推理引擎 =====
class SGLangRolloutEngine(RolloutEngine):
    """通过 SGLang HTTP 服务采样；权重经共享目录以 Hugging Face 格式同步。"""

    def __init__(
        self,
        base_url: str,
        model_path: str,
        shared_ckpt_path: str = "./sglang_ckpt",
        timeout: int = 120,
    ) -> None:
        """model_path 只用于加载 tokenizer；shared_ckpt_path 须能被服务端访问。"""
        self.base_url = base_url.rstrip("/")
        self.shared_ckpt_path = shared_ckpt_path
        self.timeout = timeout
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.http = requests

    def rollout(
        self,
        prompt_ids: Int[Tensor, "batch prompt"],
        attention_mask: Int[Tensor, "batch prompt"],
        num_generations: int,
        max_new_tokens: int,
        temperature: float = 0.8,
    ) -> RolloutResult:
        """去掉左侧 padding 后发给 /generate（每个 prompt 重复 num_generations 次），组装成右侧 padding 的结果。

        只传 temperature / max_new_tokens / stop_token_ids，其他采样参数用服务端默认值。
        """
        # 去除左侧 padding tokens，只保留有效 token
        input_ids_list = []
        for ids, mask in zip(prompt_ids, attention_mask):
            valid_ids = ids[mask.bool()].tolist()
            input_ids_list.append(valid_ids)
        all_input_ids = [
            ids for ids in input_ids_list for _ in range(num_generations)
        ]  # rows 个变长 prompt

        payload = {
            "input_ids": all_input_ids,
            "sampling_params": {
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
                "stop_token_ids": (
                    [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id else []
                ),
            },
            "return_logprob": True,
        }

        resp = self.http.post(
            f"{self.base_url}/generate", json=payload, timeout=self.timeout
        )
        resp.raise_for_status()

        results = resp.json()
        if not isinstance(results, list):
            results = [results]

        all_output_ids, all_completion_ids, all_logprobs = [], [], []
        completions = []

        for i, result in enumerate(results):
            meta = result.get("meta_info", {})
            completion_ids = meta.get("output_ids", result.get("output_ids", []))
            raw_logprobs = meta.get("output_token_logprobs", [])

            logprobs = []
            for item in raw_logprobs:
                if isinstance(item, (list, tuple)) and len(item) >= 1:
                    logprobs.append(item[0])  # 条目形如 [logprob, ...]
                elif isinstance(item, (int, float)):
                    logprobs.append(item)

            # NOTE(review): 与补全长度对齐：不足时在前面补 0，多出时保留末尾。补 0 等于 old log π = 0，
            #              服务端没返回 logprob 时不会报错，但 π_θ/π_old 会接近 0，策略梯度几乎消失。
            if len(logprobs) < len(completion_ids):
                logprobs = [0.0] * (len(completion_ids) - len(logprobs)) + logprobs
            elif len(logprobs) > len(completion_ids):
                logprobs = logprobs[-len(completion_ids) :] if completion_ids else []
            prompt = all_input_ids[i]
            full_output = prompt + completion_ids
            all_output_ids.append(full_output)
            all_completion_ids.append(completion_ids)
            all_logprobs.append(logprobs)
            completions.append(
                self.tokenizer.decode(completion_ids, skip_special_tokens=True)
            )

        device = prompt_ids.device
        max_comp_len = max(1, max(len(ids) for ids in all_completion_ids))  # C
        max_out_len = max(len(ids) for ids in all_input_ids) + max_comp_len  # total

        def pad_to_tensor(
            seqs: Sequence[list], max_len: int, pad_val: float = 0
        ) -> Num[Tensor, "rows length"]:
            """右侧补 pad_val 到 max_len 并堆叠；整数输入得 int64，含浮点时得 float32。"""
            return torch.tensor(
                [s + [pad_val] * (max_len - len(s)) for s in seqs], device=device
            )

        pad_id = self.tokenizer.pad_token_id
        return RolloutResult(
            output_ids=pad_to_tensor(all_output_ids, max_out_len, pad_val=pad_id),
            completion_ids=pad_to_tensor(
                all_completion_ids, max_comp_len, pad_val=pad_id
            ),
            per_token_logps=pad_to_tensor(all_logprobs, max_comp_len, pad_val=0.0),
            completions=completions,
            prompt_lens=torch.tensor(
                [len(ids) for ids in all_input_ids], device=device
            ),
            completion_mask=torch.tensor(
                [
                    [1] * len(ids) + [0] * (max_comp_len - len(ids))
                    for ids in all_completion_ids
                ],
                device=device,
            ),
        )

    def update_policy(self, model: torch.nn.Module) -> bool:
        """rank 0 把 float16 权重按 HF 格式写到共享目录并通知服务端加载，结果广播给各 rank。

        Args:
            model: 解开 DDP / compile 包装后需支持 save_pretrained。

        Returns:
            成功时为 True。

        Raises:
            RuntimeError: 保存或服务端加载失败（所有 rank 一起抛出）。
        """
        ok = True
        if not dist.is_initialized() or dist.get_rank() == 0:
            try:
                unwrapped = (
                    model.module
                    if isinstance(model, DistributedDataParallel)
                    else model
                )
                unwrapped = getattr(unwrapped, "_orig_mod", unwrapped)
                abs_path = os.path.abspath(self.shared_ckpt_path)
                state_dict = {
                    k: v.detach().half().cpu()
                    for k, v in unwrapped.state_dict().items()
                }
                unwrapped.save_pretrained(
                    abs_path, state_dict=state_dict, safe_serialization=False
                )
                self.tokenizer.save_pretrained(abs_path)
                resp = self.http.post(
                    f"{self.base_url}/update_weights_from_disk",
                    json={"model_path": abs_path},
                    timeout=self.timeout,
                )
                if resp.status_code != 200:
                    print(
                        f"[SGLANG WARNING] update_weights 失败: {resp.status_code}, {resp.text}"
                    )
                ok = resp.status_code == 200
            except Exception as e:
                print(f"[SGLANG WARNING] update_weights 异常: {e}")
                ok = False
        if dist.is_initialized():
            ok_t = torch.tensor(int(ok), device=next(model.parameters()).device)
            dist.broadcast(ok_t, src=0)
            dist.barrier()
            ok = bool(ok_t.item())
        if not ok:
            raise RuntimeError("SGLang update_policy failed")
        return ok

    def flush_cache(self) -> bool:
        """清空服务端缓存；HTTP 200 时返回 True。"""
        resp = self.http.post(f"{self.base_url}/flush_cache", timeout=30)
        return resp.status_code == 200

    def health(self) -> bool:
        """健康检查；请求异常视为 False。"""
        try:
            resp = self.http.get(f"{self.base_url}/health", timeout=5)
            return resp.status_code == 200
        except:
            return False


# ===== 工厂函数 =====
def create_rollout_engine(
    engine_type: str = "torch",
    policy_model: Optional[torch.nn.Module] = None,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    device: str = "cuda",
    autocast_ctx: Optional[ContextManager] = None,
    sglang_base_url: Optional[str] = None,
    sglang_model_path: Optional[str] = None,
    sglang_shared_path: Optional[str] = None,
) -> RolloutEngine:
    """按 engine_type 构造引擎。

    "torch" 使用 policy_model / tokenizer / device / autocast_ctx；"sglang" 使用三个 sglang_* 参数。

    Raises:
        ValueError: 未知的 engine_type。
    """
    if engine_type == "torch":
        return TorchRolloutEngine(policy_model, tokenizer, device, autocast_ctx)
    elif engine_type == "sglang":
        return SGLangRolloutEngine(
            sglang_base_url, sglang_model_path, sglang_shared_path
        )
    else:
        raise ValueError(f"不支持的引擎类型: {engine_type}")
