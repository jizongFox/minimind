"""
训练工具函数集合

参数统计、日志、学习率、分布式初始化、续训 checkpoint、批采样器、奖励模型、安全数学求值、重复惩罚。
"""

import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import ast
import operator
import random
import re
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler, DistributedSampler
from typing import Any, Iterator, Optional, Sequence, Union
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    PretrainedConfig,
    PreTrainedTokenizerBase,
)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


# ======== 模型参数量 ========
def get_model_params(model: torch.nn.Module, config: PretrainedConfig) -> None:
    """打印总参数量（百万）；MoE 时再打印单个 token 实际激活的参数量:

        active = total - (n_e - K) · P_e

    P_e = 名字含 "mlp.experts.0." 的参数总数（即各层第 0 个专家之和，假设各专家大小相同），
    n_e = 路由专家数，K = 每个 token 选的专家数。共享专家项在公式里加减相消。
    """
    total = sum(p.numel() for p in model.parameters()) / 1e6
    n_routed = getattr(config, "n_routed_experts", getattr(config, "num_experts", 0))
    n_active = getattr(config, "num_experts_per_tok", 0)
    n_shared = getattr(config, "n_shared_experts", 0)
    expert = (
        sum(p.numel() for n, p in model.named_parameters() if "mlp.experts.0." in n)
        / 1e6
    )
    shared_expert = (
        sum(
            p.numel()
            for n, p in model.named_parameters()
            if "mlp.shared_experts.0." in n
        )
        / 1e6
    )
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    active = base + (expert * n_active) + (shared_expert * n_shared)
    if active < total:
        Logger(f"Model Params: {total:.2f}M-A{active:.2f}M")
    else:
        Logger(f"Model Params: {total:.2f}M")


# ======== 主进程判断 ========
def is_main_process() -> bool:
    """未启用分布式，或当前为 rank 0。"""
    return not dist.is_initialized() or dist.get_rank() == 0


# ======== 日志 ========
def Logger(content: object) -> None:
    """只在主进程打印 content。"""
    if is_main_process():
        print(content)


# ======== 混合精度类型 ========
def resolve_dtype(dtype: str, device: Union[str, torch.device]) -> str:
    """请求 "bfloat16" 但目标 CUDA 设备不原生支持时回退为 "float16"；其他情况原样返回。"""
    if (
        dtype != "bfloat16"
        or not torch.cuda.is_available()
        or torch.device(device).type != "cuda"
    ):
        return dtype
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return dtype
    Logger(
        f"{torch.cuda.get_device_name(device)} 不原生支持 bfloat16，已回退为 float16"
    )
    return "float16"


# ======== 学习率 ========
def get_lr(
    current_step: int, total_steps: int, lr: float, warmup_ratio: float = 0.0
) -> float:
    """线性 warmup 后接余弦退火，终点 0.1·lr。

        W = max(1, int(warmup_ratio · N))（warmup_ratio ≤ 0 时 W = 0），N = total_steps
        step ≤ W:  lr · step / W
        否则:      lr · (0.1 + 0.45 · (1 + cos(π · (step - W) / max(1, N - W))))

    step = W 时为 lr，step = N 时为 0.1·lr；step > N 后余弦会回升。

    Args:
        current_step: 训练循环传入从 1 开始的步号；0 表示首次更新之前。
        total_steps: 总步数 N。
        lr: 峰值学习率。
        warmup_ratio: warmup 占总步数比例。
    """
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    # Training loops pass one-based steps; step 0 is before the first update.
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))


# ======== 分布式初始化 ========
def init_distributed_mode() -> int:
    """返回 local_rank。未设置环境变量 RANK 时返回 0 且不初始化；否则以 nccl 建进程组并绑定 GPU。"""
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


# ======== 随机种子 ========
def setup_seed(seed: int) -> None:
    """给 random / numpy / torch / CUDA 设种子，并让 cuDNN 使用确定性算法。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ======== 断点保存与续训 ========
def lm_checkpoint(
    lm_config: MiniMindConfig,
    weight: str = "full_sft",
    model: Optional[torch.nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    step: int = 0,
    wandb: Optional[Any] = None,
    save_dir: str = "../checkpoints",
    **kwargs: Any,
) -> Optional[dict[str, Any]]:
    """保存或读取续训文件 {save_dir}/{weight}_{hidden_size}[_moe]_resume.pth。

    传了 model 是保存模式（返回 None，此时 optimizer 必须非 None）：写入模型（CPU，保持原 dtype）、
    优化器、epoch、step、world_size、wandb_id，以及 kwargs 里非 None 的项（有 state_dict 的存 state_dict）。
    先写 .tmp 再 os.replace，避免中断留下半个文件。

    否则是读取模式：文件不存在返回 None；world_size 与保存时不同则换算 step:
        step' = step · saved_world_size // current_world_size     （让已消费样本数大致不变）
    """
    os.makedirs(save_dir, exist_ok=True)
    moe_path = "_moe" if lm_config.use_moe else ""
    resume_path = f"{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth"

    if model is not None:
        raw_model = (
            model.module if isinstance(model, DistributedDataParallel) else model
        )
        raw_model = getattr(raw_model, "_orig_mod", raw_model)
        state_dict = {k: v.cpu() for k, v in raw_model.state_dict().items()}
        wandb_id = None
        if wandb:
            if hasattr(wandb, "get_run"):
                run = wandb.get_run()
                wandb_id = getattr(run, "id", None) if run else None
            else:
                wandb_id = getattr(wandb, "id", None)

        resume_data = {
            "model": state_dict,
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
            "wandb_id": wandb_id,
        }
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, "state_dict"):
                    raw_value = (
                        value.module
                        if isinstance(value, DistributedDataParallel)
                        else value
                    )
                    raw_value = getattr(raw_value, "_orig_mod", raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    resume_data[key] = value

        resume_tmp = resume_path + ".tmp"
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)
        del state_dict, resume_data
        torch.cuda.empty_cache()
    else:  # 加载模式
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location="cpu")
            saved_ws = ckp_data.get("world_size", 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                ckp_data["step"] = ckp_data["step"] * saved_ws // current_ws
                Logger(
                    f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}'
                )
            return ckp_data
        return None


# ======== 模型初始化 ========
def init_model(
    lm_config: MiniMindConfig,
    from_weight: str = "pretrain",
    tokenizer_path: str = "../model",
    save_dir: str = "../out",
    device: str = "cuda",
) -> tuple[MiniMindForCausalLM, PreTrainedTokenizerBase]:
    """建 tokenizer 和 MiniMindForCausalLM，并载入 {save_dir}/{from_weight}_{hidden_size}[_moe].pth。

    strict=False：缺失或多余的键静默忽略（形状不匹配仍会报错）。from_weight='none' 时不载入。
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = MiniMindForCausalLM(lm_config)

    if from_weight != "none":
        moe_suffix = "_moe" if lm_config.use_moe else ""
        weight_path = (
            f"{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth"
        )
        weights = torch.load(weight_path, map_location="cpu")
        model.load_state_dict(weights, strict=False)
        del weights

    get_model_params(model, lm_config)
    Logger(
        f"Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M"
    )
    return model.to(device), tokenizer


# ======== 跳过批次采样器 ========
class SkipBatchSampler(Sampler):
    """把样本级 sampler 组成批，续训时跳过前 skip_batches 个批次。"""

    def __init__(
        self,
        sampler: Union[DistributedSampler, Sequence[int]],
        batch_size: int,
        skip_batches: int = 0,
    ) -> None:
        """sampler 产出样本下标且支持 len()。"""
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self) -> Iterator[list[int]]:
        """逐批产出下标；末尾不足 batch_size 的批次保留（前提是已跳够 skip_batches 批）。"""
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self) -> int:
        """剩余批次数 max(0, ⌈n / batch_size⌉ - skip_batches)。"""
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


# ======== 奖励模型 ========
class LMForRewardModel:
    """外部奖励模型的包装：调用其远程代码提供的 get_score 给 (对话, 回复) 打分。"""

    def __init__(
        self, model_path: str, device: str = "cuda", dtype: torch.dtype = torch.float16
    ) -> None:
        """以 trust_remote_code 加载奖励模型和 tokenizer，并置 eval。"""
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(
            model_path, torch_dtype=dtype, trust_remote_code=True
        )
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages: list[dict[str, str]], response: str) -> float:
        """
        把历史轮次和当前提问合并成一条 user 消息，与 response 组成单轮对话后打分。

        Args:
            messages: {role, content} 列表，最后一条是当前提问。
            response: 待评分回复。

        Returns:
            奖励模型分数，截断到 [-3, 3]。
        """
        history_text = "\n".join(
            [f"{m['role']}: {m['content']}" for m in messages[:-1]]
        )
        last_query = messages[-1]["content"] if messages else ""
        message_context = (
            f"{history_text}\n以上是对话历史。我的新问题是：\n{last_query}"
            if history_text
            else last_query
        )
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response},
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)


# ======== 数学表达式安全求值 ========
def safe_math_eval(expression: object) -> Union[int, float, complex]:
    """对模型生成的数学表达式求值：支持 + - * / // % **、math 白名单函数与 pi/e/tau 常量。

    遍历 AST 求值，只接受数字常量和上述运算符 / 函数 / 常量。^ × ÷ − ² ³ 与全角括号先做替换。

    Args:
        expression: 先转成 str；替换并去空白后长度须在 1..512。

    Returns:
        int 或 float；负数的非整数次幂按 Python 语义得到 complex。

    Raises:
        ValueError: 语法或节点不支持、表达式为空或过长、幂结果过大、math 定义域错误。
        ZeroDivisionError, OverflowError: 求值时产生，原样抛出。
    """

    def pow_guard(
        base: complex, exp: complex
    ) -> Union[
        int, float, complex
    ]:  # 幂运算统一走这里，拦截 9**9**9 / 10**99999 这类把进程算死的输入
        """base ** exp；拒绝 |exp| > 1e4，或 |base| > 1 且 |exp| · log10|base| > 100（量级超过 10^100）。"""
        if abs(exp) > 1e4 or (abs(base) > 1 and abs(exp) * math.log10(abs(base)) > 100):
            raise ValueError("幂运算结果过大")
        return base**exp

    def resolve(
        node: ast.AST,
    ) -> Optional[str]:  # 同时兼容 sqrt(4) 与 math.sqrt(4) 两种写法
        """Name → 名字；math.xxx → "xxx"；其他节点返回 None。"""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute) and getattr(node.value, "id", "") == "math":
            return node.attr

    def walk(node: ast.AST) -> Union[int, float, complex]:
        """递归求值一个 AST 节点；不支持的节点抛 ValueError。"""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        name = resolve(node)
        if name in consts:
            return consts[name]
        if isinstance(node, ast.UnaryOp):
            return unary_ops[type(node.op)](walk(node.operand))
        if isinstance(node, ast.BinOp):
            return bin_ops[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.Call) and not node.keywords:
            return funcs[resolve(node.func)](*map(walk, node.args))
        raise ValueError(f"不支持的表达式语法: {type(node).__name__}")

    consts = {"pi": math.pi, "e": math.e, "tau": math.tau}
    funcs = {
        "pow": pow_guard,
        **{
            n: getattr(math, n)
            for n in "sqrt exp log log2 log10 sin cos tan asin acos atan atan2 sinh cosh tanh floor ceil trunc fabs fmod hypot gcd degrees radians".split()
        },
    }
    bin_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: pow_guard,
    }
    unary_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    chars = str.maketrans(
        {
            "^": "**",
            "×": "*",
            "÷": "/",
            "−": "-",
            "²": "**2",
            "³": "**3",
            "（": "(",
            "）": ")",
        }
    )
    expr = str(expression).translate(chars).strip()
    if not expr or len(expr) > 512:
        raise ValueError("表达式为空或过长")
    try:
        return walk(ast.parse(expr, mode="eval").body)
    except (KeyError, SyntaxError, TypeError):
        raise ValueError("不支持的表达式语法") from None


# ======== 重复惩罚 ========
def rep_penalty(text: str, n: int = 3, cap: float = 0.5) -> float:
    """按重复 n-gram 比例给出惩罚值 ∈ [0, cap]。

    分词（先转小写）：CJK 逐字，其他单词字符按连续串，标点单独成词。设共 G 个 n-gram、其中不同的 U 个:
        penalty = min(cap, (G - U) / G · 2·cap)
    即重复比例达到 50% 时封顶；词数不足 n 时为 0。
    """
    cjk = (
        "\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
        "\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f"
    )
    toks = re.findall(rf"[{cjk}]|[^\W{cjk}]+|[^\w\s]", text.lower())
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return (
        min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams))
        if grams
        else 0.0
    )
