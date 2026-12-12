"""
# 如果使用sglang加速，需通过以下命令首先启动（transformers格式）模型：
python -m sglang.launch_server --model-path ./minimind-3 --attention-backend triton --host 0.0.0.0 --port 8998
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import requests
import torch
import torch.distributed as dist
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, TYPE_CHECKING
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from jaxtyping import Bool, Float, Int64, Num
    from transformers import PreTrainedTokenizerBase

    PromptIds = Int64[Tensor, "batch prompt_seq"]
    PromptMask = Bool[Tensor, "batch prompt_seq"] | Num[Tensor, "batch prompt_seq"]


# ===== 计算每个 token 的 logprob =====
def compute_per_token_logps(
    model: torch.nn.Module, input_ids: 'Int64[Tensor, "batch seq"]', n_keep: int,
    attention_mask: 'Bool[Tensor, "batch seq"] | Num[Tensor, "batch seq"] | None' = None,
) -> 'Float[Tensor, "batch kept"]':
    """Score the final n_keep IDs using logits one position before each target.

    IDs and the optional attention mask are (batch, seq). For positive n_keep,
    seq must include a preceding token so the result is (batch, n_keep).
    Nonpositive n_keep returns an empty (batch, 0) float32 tensor.
    """
    if n_keep <= 0:
        return input_ids.new_empty((input_ids.size(0), 0), dtype=torch.float32)
    unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
    input_ids = input_ids.detach().clone() if input_ids.is_inference() else input_ids
    # 序列长度 S，保留 R=n_keep 个目标。取末 R+1 个位置再丢掉最后一项，
    # 使第 S-R-1+j 个 logit 预测第 S-R+j 个 ID，输出从 [B,R,V] 约简到 [B,R]。
    logits = unwrapped(input_ids, attention_mask=attention_mask, logits_to_keep=n_keep + 1).logits[:, :-1, :]
    per_token_logps = []
    for logits_row, ids_row in zip(logits, input_ids[:, -n_keep:]):
        ids_row = ids_row.detach().clone() if ids_row.is_inference() else ids_row
        per_token_logps.append(
            torch.gather(logits_row.log_softmax(dim=-1), 1, ids_row.unsqueeze(1)).squeeze(1)
        )
    return torch.stack(per_token_logps)


# ===== Rollout 结果 =====
@dataclass
class RolloutResult:
    """Rows are grouped by prompt, with num_generations rows per prompt.

    output_ids is (rows, full_seq), completion_ids, per_token_logps, and
    completion_mask are (rows, completion_seq), and prompt_lens is (rows,).
    Full rows have different padding conventions in the two backends.
    """
    output_ids: Tensor
    completion_ids: Tensor
    per_token_logps: Tensor
    completions: List[str]
    prompt_lens: Tensor
    completion_mask: Tensor


# ===== Rollout 引擎抽象基类 =====
class RolloutEngine(ABC):
    """Expand B prompts into B*G samples in prompt-major order.

    For each row i, prompt_lens[i] + j locates completion token j in output_ids.
    Its predictive logit occurs one position earlier. Use completion_mask to
    exclude backend padding before applying task-specific EOS rules.
    """
    tokenizer = None
    
    @abstractmethod
    def rollout(self, prompt_ids: 'PromptIds', attention_mask: 'PromptMask', num_generations: int, max_new_tokens: int, temperature: float = 0.8) -> RolloutResult:
        """Sample multiple completions per prompt from IDs and mask (batch, prompt_seq).

        The result uses the row, full-sequence and completion axes in RolloutResult.
        """
        pass
    
    @abstractmethod
    def update_policy(self, model: torch.nn.Module) -> bool | None:
        """Replace or synchronize the sampling policy with model."""
        pass


# ===== PyTorch 原生推理引擎 =====
class TorchRolloutEngine(RolloutEngine):
    """Sample with the local decoder, then score the sampled IDs in a second pass.

    Stored log-probabilities use raw model logits. Temperature and top-k/top-p
    used during generation are not reapplied when computing these scores.
    """
    def __init__(self, policy_model: torch.nn.Module, tokenizer: 'PreTrainedTokenizerBase', device: str = "cuda", autocast_ctx: 'AbstractContextManager | None' = None) -> None:
        """Store the local policy, tokenizer, nominal device, and optional autocast context."""
        self.policy_model = policy_model
        self.tokenizer = tokenizer
        self.device = device
        self.autocast_ctx = autocast_ctx
    
    def rollout(self, prompt_ids: 'PromptIds', attention_mask: 'PromptMask', num_generations: int, max_new_tokens: int, temperature: float = 0.8) -> RolloutResult:
        """Sample from (batch, prompt_seq) IDs and mask, preserving prompt padding.

        The result has rows=batch*num_generations, full_seq=prompt_seq+completion_seq,
        and marks all (rows, completion_seq) positions visible, including repeated EOS.
        """
        model = self.policy_model.module if isinstance(self.policy_model, DistributedDataParallel) else self.policy_model
        ctx = self.autocast_ctx if self.autocast_ctx else nullcontext()
        with torch.no_grad(), ctx:
            # repeat_interleave 将同一提示的 G 行放在一起。左填充占用位置，故各行起点都是 P。
            output_ids = model.generate(
                input_ids=prompt_ids.repeat_interleave(num_generations, dim=0),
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
            full_mask = torch.cat([attention_mask.repeat_interleave(num_generations, dim=0), attention_mask.new_ones(output_ids.size(0), completion_ids.size(1))], dim=1)
            per_token_logps = compute_per_token_logps(self.policy_model, output_ids, completion_ids.size(1), attention_mask=full_mask)
        completions = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        return RolloutResult(output_ids, completion_ids, per_token_logps, completions,
                             prompt_ids.new_full((output_ids.size(0),), prompt_len),
                             attention_mask.new_ones(output_ids.size(0), completion_ids.size(1)))
    
    def update_policy(self, model: torch.nn.Module) -> None:
        """Replace the local policy reference without copying weights."""
        self.policy_model = model


# ===== SGLang HTTP API 推理引擎 =====
class SGLangRolloutEngine(RolloutEngine):
    """Pack remote completions after each unpadded prompt, then right-pad rows.

    The full width is max_i(P_i) + max(1, max_i(R_i)). A separate completion
    grid starts at column zero for every row and stores server log-probs.
    """
    def __init__(self, base_url: str, model_path: str, shared_ckpt_path: str = "./sglang_ckpt", timeout: int = 120) -> None:
        """Configure the server, load its tokenizer, and record the timeout in seconds."""
        self.base_url = base_url.rstrip('/')
        self.shared_ckpt_path = shared_ckpt_path
        self.timeout = timeout
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.http = requests
    
    def rollout(self, prompt_ids: 'PromptIds', attention_mask: 'PromptMask', num_generations: int, max_new_tokens: int, temperature: float = 0.8) -> RolloutResult:
        """Strip masked positions from (batch, prompt_seq) inputs and sample via HTTP.

        Restore results on the prompt device. Output rows are right padded to
        max valid prompt length plus max completion length. Completion IDs,
        log-probs, and mask are (batch*num_generations, completion_seq), with
        completion_seq at least one. Missing leading log-probs are zero-filled.
        """
        # 去除左侧 padding tokens，只保留有效 token
        input_ids_list = []
        for ids, mask in zip(prompt_ids, attention_mask):
            valid_ids = ids[mask.bool()].tolist()
            input_ids_list.append(valid_ids)
        all_input_ids = [ids for ids in input_ids_list for _ in range(num_generations)]
        
        payload = {
            "input_ids": all_input_ids,
            "sampling_params": {
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
                "stop_token_ids": [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id else [],
            },
            "return_logprob": True,
        }
        
        resp = self.http.post(f"{self.base_url}/generate", json=payload, timeout=self.timeout)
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
                    logprobs.append(item[0])
                elif isinstance(item, (int, float)):
                    logprobs.append(item)
            
            # 按右端对齐分数与 token。前缀补的 0 是缺失值占位，completion_mask 仅按 ID 数构造。
            if len(logprobs) < len(completion_ids):
                logprobs = [0.0] * (len(completion_ids) - len(logprobs)) + logprobs
            elif len(logprobs) > len(completion_ids):
                logprobs = logprobs[-len(completion_ids):] if completion_ids else []
            prompt = all_input_ids[i]
            full_output = prompt + completion_ids
            all_output_ids.append(full_output)
            all_completion_ids.append(completion_ids)
            all_logprobs.append(logprobs)
            completions.append(self.tokenizer.decode(completion_ids, skip_special_tokens=True))
        
        device = prompt_ids.device
        max_comp_len = max(1, max(len(ids) for ids in all_completion_ids))
        max_out_len = max(len(ids) for ids in all_input_ids) + max_comp_len
        
        def pad_to_tensor(seqs: list[list[int]] | list[list[float]], max_len: int, pad_val: int | float = 0) -> 'Num[Tensor, "rows padded_seq"]':
            """Right-pad ragged rows to (len(seqs), max_len) on the prompt device."""
            # 第 i 行右补 max_len-len(s_i) 项。ID 用 pad_id，log p 用 0，是否有效由独立掩码决定。
            return torch.tensor([s + [pad_val] * (max_len - len(s)) for s in seqs], device=device)
        
        pad_id = self.tokenizer.pad_token_id
        return RolloutResult(
            output_ids=pad_to_tensor(all_output_ids, max_out_len, pad_val=pad_id),
            completion_ids=pad_to_tensor(all_completion_ids, max_comp_len, pad_val=pad_id),
            per_token_logps=pad_to_tensor(all_logprobs, max_comp_len, pad_val=0.0),
            completions=completions,
            prompt_lens=torch.tensor([len(ids) for ids in all_input_ids], device=device),
            completion_mask=torch.tensor([[1] * len(ids) + [0] * (max_comp_len - len(ids)) for ids in all_completion_ids], device=device),
        )
    
    def update_policy(self, model: torch.nn.Module) -> bool:
        """Export CPU half weights on rank zero and reload them on the server.

        Synchronize distributed ranks and raise RuntimeError on reload failure.
        """
        ok = True
        if not dist.is_initialized() or dist.get_rank() == 0:
            try:
                unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
                unwrapped = getattr(unwrapped, '_orig_mod', unwrapped)
                abs_path = os.path.abspath(self.shared_ckpt_path)
                state_dict = {k: v.detach().half().cpu() for k, v in unwrapped.state_dict().items()}
                unwrapped.save_pretrained(abs_path, state_dict=state_dict, safe_serialization=False)
                self.tokenizer.save_pretrained(abs_path)
                resp = self.http.post(f"{self.base_url}/update_weights_from_disk", json={"model_path": abs_path}, timeout=self.timeout)
                if resp.status_code != 200: print(f"[SGLANG WARNING] update_weights 失败: {resp.status_code}, {resp.text}")
                ok = resp.status_code == 200
            except Exception as e:
                print(f"[SGLANG WARNING] update_weights 异常: {e}"); ok = False
        if dist.is_initialized():
            ok_t = torch.tensor(int(ok), device=next(model.parameters()).device)
            dist.broadcast(ok_t, src=0); dist.barrier(); ok = bool(ok_t.item())
        if not ok: raise RuntimeError("SGLang update_policy failed")
        return ok
    
    def flush_cache(self) -> bool:
        """Request cache invalidation and report whether the server returned 200."""
        resp = self.http.post(f"{self.base_url}/flush_cache", timeout=30)
        return resp.status_code == 200
    
    def health(self) -> bool:
        """Return whether the health endpoint responds with 200 within five seconds."""
        try:
            resp = self.http.get(f"{self.base_url}/health", timeout=5)
            return resp.status_code == 200
        except:
            return False


# ===== 工厂函数 =====
def create_rollout_engine(
    engine_type: str = "torch",
    policy_model: torch.nn.Module | None = None,
    tokenizer: 'PreTrainedTokenizerBase | None' = None,
    device: str = "cuda",
    autocast_ctx: 'AbstractContextManager | None' = None,
    sglang_base_url: str | None = None,
    sglang_model_path: str | None = None,
    sglang_shared_path: str | None = None,
) -> RolloutEngine:
    """Select the local or HTTP backend using its corresponding arguments.

    Local rollouts require a policy and tokenizer. SGLang needs a server URL
    and model path, plus a shared checkpoint path to synchronize weights.
    Unknown engine types raise ValueError.
    """
    if engine_type == "torch":
        return TorchRolloutEngine(policy_model, tokenizer, device, autocast_ctx)
    elif engine_type == "sglang":
        return SGLangRolloutEngine(sglang_base_url, sglang_model_path, sglang_shared_path)
    else:
        raise ValueError(f"不支持的引擎类型: {engine_type}")
