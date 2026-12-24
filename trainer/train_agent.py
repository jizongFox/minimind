"""Agent RL：多轮工具调用 rollout + GRPO / CISPO 更新（公式见 train_grpo.py）。

每个样本生成 G 条多轮轨迹:  prompt ids + [模型生成段, 工具观察段, 模型生成段, …]
只有模型生成段（不含 EOS）的 mask 为 1、参与 loss。请在 trainer/ 目录下运行。
"""

import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import re
import gc
import json
import math
import random
import argparse
import warnings
import torch
import torch.nn.functional as F
import torch.distributed as dist
from contextlib import nullcontext
from typing import Any, Callable, Iterable, Optional, cast
from jaxtyping import Float
from torch import Tensor
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import AgentRLDataset
from trainer.trainer_utils import (
    Logger,
    is_main_process,
    lm_checkpoint,
    init_distributed_mode,
    setup_seed,
    SkipBatchSampler,
    init_model,
    LMForRewardModel,
    safe_math_eval,
    rep_penalty,
    resolve_dtype,
)
from trainer.rollout_engine import (
    create_rollout_engine,
    compute_per_token_logps,
    RolloutEngine,
)

warnings.filterwarnings("ignore")

# ================================ 工具与 Reward = Start ================================

# ======== 工具定义 ========
# OpenAI function-calling 格式的工具 schema
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_math",
            "description": "计算数学表达式",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unit_converter",
            "description": "单位换算",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "获取天气",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取时间",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {"type": "string", "default": "Asia/Shanghai"}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "查询汇率",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "translate_text",
            "description": "翻译文本",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "target_language": {"type": "string"},
                },
                "required": ["text", "target_language"],
            },
        },
    },
]

# ======== 模拟数据 ========
WEATHER_DATA = {
    "北京": ("28°C", "晴"),
    "上海": ("15°C", "多云"),
    "广州": ("32°C", "闷热"),
    "深圳": ("30°C", "晴"),
    "杭州": ("22°C", "阴"),
    "成都": ("18°C", "小雨"),
    "武汉": ("25°C", "多云"),
    "南京": ("20°C", "晴"),
    "西安": ("16°C", "大风"),
    "重庆": ("26°C", "阴"),
    "Tokyo": ("12°C", "晴"),
    "New York": ("8°C", "多云"),
    "London": ("5°C", "小雨"),
    "Paris": ("10°C", "阴"),
    "Sydney": ("25°C", "晴朗"),
}
TIME_DATA = {
    "Asia/Shanghai": "2025-03-07 14:30:00",
    "America/New_York": "2025-03-07 01:30:00",
    "Europe/London": "2025-03-07 06:30:00",
    "Asia/Tokyo": "2025-03-07 15:30:00",
    "Europe/Paris": "2025-03-07 07:30:00",
    "Australia/Sydney": "2025-03-07 17:30:00",
}
EXCHANGE_DATA = {
    ("USD", "CNY"): 7.21,
    ("EUR", "CNY"): 7.85,
    ("GBP", "CNY"): 9.12,
    ("JPY", "CNY"): 0.048,
    ("USD", "EUR"): 0.92,
    ("USD", "GBP"): 0.79,
    ("CNY", "JPY"): 20.83,
    ("AUD", "CNY"): 4.72,
}
TRANSLATE_DATA = {
    ("你好世界", "english"): "Hello World",
    ("Good morning", "chinese"): "早上好",
    ("今天天气真好", "english"): "The weather is nice today",
    ("I love programming", "chinese"): "我喜欢编程",
    ("机器学习很有趣", "english"): "Machine learning is interesting",
    ("Happy birthday", "chinese"): "生日快乐",
}
# NOTE(review): 只做乘法换算，摄氏 / 华氏缺少 ±32 偏移（0°C → 0°F，已实测），会影响依赖工具结果的奖励。
UNIT_DATA = {
    "km_miles": 0.621371,
    "miles_km": 1.60934,
    "kg_pounds": 2.20462,
    "pounds_kg": 0.453592,
    "meters_feet": 3.28084,
    "feet_meters": 0.3048,
    "celsius_fahrenheit": 1.8,
    "fahrenheit_celsius": 0.5556,
}

# ======== 模拟执行 ========
# 工具名 → (arguments 字典 → 结果字典)
MOCK_RESULTS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "calculate_math": lambda args: {
        "result": str(safe_math_eval(args.get("expression", "0")))
    },
    "unit_converter": lambda args: {
        "result": round(
            float(args.get("value", 0))
            * UNIT_DATA.get(
                f"{args.get('from_unit', '').lower()}_{args.get('to_unit', '').lower()}",
                1,
            ),
            4,
        )
    },
    "get_current_weather": lambda args: (
        lambda w: {
            "city": args.get("location"),
            "temperature": w[0],
            "humidity": "65%",
            "condition": w[1],
        }
    )(WEATHER_DATA.get(args.get("location"), ("22°C", "晴"))),
    "get_current_time": lambda args: {
        "datetime": TIME_DATA.get(
            args.get("timezone", "Asia/Shanghai"), "2025-03-07 14:30:00"
        ),
        "timezone": args.get("timezone", "Asia/Shanghai"),
    },
    "get_exchange_rate": lambda args: {
        "from": args.get("from_currency"),
        "to": args.get("to_currency"),
        "rate": EXCHANGE_DATA.get(
            (args.get("from_currency"), args.get("to_currency")), 1.0
        ),
    },
    "translate_text": lambda args: {
        "translated_text": TRANSLATE_DATA.get(
            (args.get("text"), args.get("target_language")), args.get("text", "")
        )
    },
}

# ======== 参数校验 ========
# 工具名 → 参数是否合格（按真值判断，返回值未必是 bool）
CHECK_ARGS: dict[str, Callable[[dict[str, Any]], object]] = {
    "calculate_math": lambda a: bool(a.get("expression")),
    "unit_converter": lambda a: a.get("value") is not None
    and a.get("from_unit")
    and a.get("to_unit"),
    "get_current_weather": lambda a: bool(a.get("location")),
    "get_current_time": lambda a: True,
    "get_exchange_rate": lambda a: bool(a.get("from_currency"))
    and bool(a.get("to_currency")),
    "translate_text": lambda a: bool(a.get("text")) and bool(a.get("target_language")),
}


# ======== 工具调用解析与执行 ========
def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """提取 <tool_call>…</tool_call> 里的 JSON 对象；解析失败或不是对象的跳过。

    name 归一为 str，arguments 归一为 dict（字符串会再解析一次，失败为 {}）。
    """
    calls = []
    for m in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL):
        try:
            call = json.loads(m.strip())
        except:
            continue
        if not isinstance(call, dict):
            continue
        args = call.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (ValueError, RecursionError):
                args = {}
        call["name"], call["arguments"] = str(call.get("name", "")), (
            args if isinstance(args, dict) else {}
        )
        calls.append(call)
    return calls


def execute_tool(
    name: str, args: dict[str, Any], valid_names: Optional[set[str]] = None
) -> dict[str, Any]:
    """执行模拟工具；未知工具、本样本未提供、参数不合格或执行异常时返回 {"error": ...}。"""
    fn = MOCK_RESULTS.get(name)
    if not fn:
        return {"error": f"未知工具: {name}"}
    if valid_names is not None and name not in valid_names:
        return {"error": f"当前样本未提供工具: {name}"}
    if not CHECK_ARGS[name](args):
        return {"error": f"工具参数无效: {name}"}
    try:
        return fn(args)
    except Exception as e:
        return {"error": f"工具执行失败: {str(e)[:80]}"}


# ======== 多轮 Rollout ========
def rollout_single(
    rollout_engine: RolloutEngine,
    tokenizer: PreTrainedTokenizerBase,
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]],
    max_turns: int = 3,
    max_new_tokens: int = 256,
    open_thinking: bool = False,
    device: str = "cuda",
) -> tuple[str, str, list[int], list[int], list[int], list[float], list[str], bool]:
    """单条多轮轨迹：生成 → 解析 tool_call → 执行 → 把观察接到序列后继续生成。

    按 token 拼接：下一轮输入 = prompt_ids + response_ids，已生成的 token 不重新分词。

    Args:
        rollout_engine: 采样引擎（temperature 固定 0.8）。
        tokenizer: 带 chat template 的分词器。
        messages: 会被原地追加 assistant / tool 消息。
        tools: 本样本可用的工具 schema。
        max_turns: 最多生成轮数。
        max_new_tokens: 每轮生成上限。
        open_thinking: 是否以开启 thinking 的生成前缀采样。
        device: 输入张量所在设备。

    Returns:
        (final_output, final_context, prompt_ids, response_ids, response_mask,
         response_old_logps, turn_outputs, unfinished):
            final_output: 最后一轮生成文本；
            final_context: 渲染出的完整文本，只用于调试打印；
            response_ids / response_mask / response_old_logps 等长: mask = 1 是模型生成的非 EOS token，
                EOS 和观察 token 为 0（观察 token 的 logp 记 0）；
            turn_outputs: 各轮生成文本；
            unfinished: 最后一轮仍在调用工具，没有机会给出最终回答。
    """
    valid_names = {t["function"]["name"] for t in tools} if tools else set()
    all_outputs = []
    prompt_ids = None
    response_ids = []
    response_mask = []
    response_old_logps = []
    final_context = ""
    unfinished = False
    for turn in range(max_turns):
        context = cast(
            str,
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                tools=tools,
                open_thinking=open_thinking,
            ),
        )
        if prompt_ids is None:
            prompt_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
        # [1, 当前长度]
        input_ids = torch.tensor([prompt_ids + response_ids], device=device)
        rollout_result = rollout_engine.rollout(
            prompt_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            num_generations=1,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
        )
        # batch = 1: 按 completion_mask 取本轮实际生成的 token
        valid_len = int(rollout_result.completion_mask[0].sum().item())
        new_ids = rollout_result.completion_ids[0, :valid_len].tolist()
        new_logps = rollout_result.per_token_logps[0, :valid_len].tolist()
        if len(new_ids) != len(new_logps):
            raise RuntimeError(
                f"rollout token/logprob length mismatch: {len(new_ids)} vs {len(new_logps)}"
            )
        new_text = rollout_result.completions[0]
        all_outputs.append(new_text)
        response_ids.extend(new_ids)
        # NOTE(review): EOS 的 mask 恒为 0，停止行为从不参与 RL 训练（GRPO / PPO 脚本是包含 EOS 的）。
        #              需确认是否有意为之。
        response_mask.extend([int(t != tokenizer.eos_token_id) for t in new_ids])
        response_old_logps.extend(new_logps)
        final_context = context + new_text
        calls = parse_tool_calls(new_text)
        if not calls:
            break
        unfinished = turn == max_turns - 1
        assistant_message = {"role": "assistant", "content": new_text}
        messages.append(assistant_message)
        for call in calls:
            result = execute_tool(call["name"], call["arguments"], valid_names)
            result_str = json.dumps(result, ensure_ascii=False)[
                :2048
            ]  # 防止天文数字撑爆tokenizer
            messages.append({"role": "tool", "content": result_str})

        # 用占位符切出模板在本轮 assistant 内容之后追加的文本（结束符、tool_response、下一个生成前缀），单独分词后接上
        marker = f"<|agent_observation_{id(messages)}_{len(response_ids)}|>"
        assistant_message["content"] += marker
        marked_context = cast(
            str,
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=not unfinished,
                tools=tools,
                open_thinking=open_thinking,
            ),
        )
        assistant_message["content"] = new_text
        _, found, observation = marked_context.partition(marker)
        if not found:
            raise RuntimeError(
                "chat template did not preserve the assistant content boundary"
            )
        obs_delta = tokenizer(observation, add_special_tokens=False)["input_ids"]
        # 生成段已以 EOS 结尾时，去掉观察段开头重复的 EOS
        if (
            new_ids
            and new_ids[-1] == tokenizer.eos_token_id
            and obs_delta[:1] == [tokenizer.eos_token_id]
        ):
            obs_delta = obs_delta[1:]
        observe_context = cast(
            str,
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=not unfinished,
                tools=tools,
                open_thinking=open_thinking,
            ),
        )
        response_ids.extend(obs_delta)
        # 观察 token 不参与 loss
        response_mask.extend([0] * len(obs_delta))
        response_old_logps.extend([0.0] * len(obs_delta))
        final_context = observe_context

    final_output = all_outputs[-1] if all_outputs else ""
    prompt_ids = prompt_ids or []
    return (
        final_output,
        final_context,
        prompt_ids,
        response_ids,
        response_mask,
        response_old_logps,
        list(all_outputs),
        unfinished,
    )


def rollout_batch(
    rollout_engine: RolloutEngine,
    tokenizer: PreTrainedTokenizerBase,
    messages_batch: list[list[dict[str, Any]]],
    tools_batch: list[Optional[list[dict[str, Any]]]],
    num_gen: int,
    max_turns: int = 3,
    max_new_tokens: int = 256,
    thinking_ratio: float = 0.5,
    device: str = "cuda",
) -> tuple[
    list[str],
    list[str],
    list[list[int]],
    list[list[int]],
    list[list[int]],
    list[list[float]],
    list[list[str]],
    list[bool],
]:
    """逐样本串行生成 num_gen 条轨迹。

    返回 8 个长度 B·num_gen 的列表（按样本分组），依次对应 rollout_single 的返回字段。
    是否开启 thinking 按样本抽一次，同组轨迹共享。输入 messages 不被修改。
    """
    all_completions = []
    all_contexts = []
    all_prompt_ids = []
    all_response_ids = []
    all_response_masks = []
    all_response_old_logps = []
    all_turn_outputs = []
    all_unfinished = []
    for messages, tools in zip(messages_batch, tools_batch):
        open_thinking = random.random() < thinking_ratio
        for _ in range(num_gen):
            msgs_copy = [dict(m) for m in messages]
            (
                completion,
                context,
                prompt_ids,
                response_ids,
                response_mask,
                response_old_logps,
                turn_outputs,
                unfinished,
            ) = rollout_single(
                rollout_engine,
                tokenizer,
                msgs_copy,
                tools,
                max_turns,
                max_new_tokens,
                open_thinking,
                device,
            )
            all_completions.append(completion)
            all_contexts.append(context)
            all_prompt_ids.append(prompt_ids)
            all_response_ids.append(response_ids)
            all_response_masks.append(response_mask)
            all_response_old_logps.append(response_old_logps)
            all_turn_outputs.append(turn_outputs)
            all_unfinished.append(unfinished)
    return (
        all_completions,
        all_contexts,
        all_prompt_ids,
        all_response_ids,
        all_response_masks,
        all_response_old_logps,
        all_turn_outputs,
        all_unfinished,
    )


# ======== Reward 计算 ========
def validate_gt_in_text(text: object, gt_list: Iterable[object]) -> set[object]:
    """返回 gt_list 中在 text 里命中的元素集合（重复的标准答案只计一次）。

    数值答案: 去掉 text 里的逗号后提取独立数字，绝对误差 < 1e-6 即命中；
    其他答案: 不区分大小写的子串匹配。
    """
    text, text_num = str(text), str(text).replace(",", "")
    nums = [
        float(x)
        for x in re.findall(
            r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_]|\.\d)", text_num
        )
    ]
    return {
        g
        for g in gt_list
        if (s := str(g).strip())
        and (
            any(abs(float(s.replace(",", "")) - n) < 1e-6 for n in nums)
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s.replace(",", ""))
            else s.lower() in text.lower()
        )
    }


def calculate_rewards(
    prompts: list[str],
    completions: list[str],
    gt_batch: list[list[Any]],
    tools_batch: list[Optional[list[dict[str, Any]]]],
    num_gen: int,
    reward_model: Optional[LMForRewardModel] = None,
    device: str = "cuda",
    turn_outputs_batch: Optional[list[list[str]]] = None,
    unfinished_batch: Optional[list[bool]] = None,
) -> Float[Tensor, " rows"]:
    """轨迹级奖励，每条截断到 [-3, 3]；completions[i] 属于样本 i // num_gen。

    公共项: -0.5 × Σ_轮 |<tool_call> 个数 - </tool_call> 个数|（只看各轮 </think> 之后的部分）
    没有任何工具调用（只看最后一轮）:
        长度 [5, 800] 记 +0.5 否则 -0.5
        含 </think>: 思考长度 [20, 300] 记 +1.0 否则 -0.5；恰好一个 </think> +0.25 否则 -0.25
        + reward_model 分数（若提供） - rep_penalty
    有工具调用（len(gt) 视为应调用次数）:
        gap = |合法调用数 - len(gt)| + max(0, 总调用数 - 合法调用数)；gap = 0 记 +0.5，否则 -0.5·gap
        + 2.5 × 命中的 gt 数 / len(gt)   在最后一轮最后一个 </tool_call> 之后匹配；未完成按空回答
        未完成 -0.5；- rep_penalty

    Args:
        prompts: 每个样本渲染后的 prompt（给奖励模型抽取历史）。
        completions: 每条轨迹最后一轮的文本。
        gt_batch: 每个样本的标准答案列表。
        tools_batch: 每个样本的工具 schema。
        num_gen: 每个样本的轨迹数。
        reward_model: 可选奖励模型。
        device: 返回张量所在设备。
        turn_outputs_batch: 每条轨迹各轮文本；None 时只用 completions。
        unfinished_batch: 每条轨迹是否未完成。

    Returns:
        [B·num_gen]，float32。
    """
    rewards = torch.zeros(len(completions), device=device)
    for idx, response in enumerate(completions):
        reward, answer = 0.0, response
        sample_idx = idx // num_gen
        tools = tools_batch[sample_idx]
        turn_outputs = (
            turn_outputs_batch[idx] if turn_outputs_batch is not None else [response]
        )
        unfinished = unfinished_batch[idx] if unfinished_batch is not None else False
        turn_answers = [
            (
                turn.split("</think>", 1)[-1].strip()
                if "</think>" in turn
                else turn.strip()
            )
            for turn in turn_outputs
        ]
        answer = turn_answers[-1] if turn_answers else response.strip()
        valid_names = {t["function"]["name"] for t in tools} if tools else set()
        tool_calls = []
        for turn_answer in turn_answers:
            tool_calls.extend(parse_tool_calls(turn_answer))  # 解析tool调用
        reward -= 0.5 * sum(
            abs(turn.count("<tool_call>") - turn.count("</tool_call>"))
            for turn in turn_answers
        )  # 标签扣分
        # -------- 无工具调用：格式+reward奖励 --------
        # NOTE(review): 这个分支完全不看 gt：本该调用工具却直接回答，仍可拿到满分 3.0（已实测）。
        if not tool_calls:
            reward += 0.5 if 5 <= len(response.strip()) <= 800 else -0.5  # 长度分
            if "</think>" in response:
                think, answer = response.split("</think>", 1)
                reward += 1.0 if 20 <= len(think.strip()) <= 300 else -0.5  # 思考长度分
                reward += (
                    0.25 if response.count("</think>") == 1 else -0.25
                )  # 思考闭合分
                answer = answer.strip()
            if reward_model is not None:
                prompt = prompts[sample_idx]
                pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
                matches = re.findall(pattern, prompt, re.DOTALL)
                messages = [
                    {"role": role, "content": content.strip()}
                    for role, content in matches
                ]
                score = reward_model.get_score(messages, answer)
                reward += score  # RM分
            reward -= rep_penalty(answer)
            rewards[idx] = max(min(reward, 3.0), -3.0)  # 总分Clip
        # -------- 有工具调用：执行结果奖励 --------
        else:
            gt = gt_batch[sample_idx]
            valid_call_count = 0
            for tool_call in tool_calls:
                name, raw = tool_call["name"], tool_call["arguments"]
                check = CHECK_ARGS.get(name)
                valid_call_count += int(
                    bool(name in valid_names and check and check(raw))
                )
            tool_gap = abs(valid_call_count - len(gt)) + max(
                0, len(tool_calls) - valid_call_count
            )  # tool数差值
            reward += 0.5 if tool_gap == 0 else -0.5 * tool_gap  # tool对齐分

            final_text = (
                ""
                if unfinished
                else (
                    answer.split("</tool_call>")[-1]
                    if "</tool_call>" in answer
                    else answer
                )
            )
            # NOTE(review): verified 是集合而分母是 len(gt)，gt 有重复值时拿不到满分（['5','5'] 最多命中一半，已实测）。
            verified = validate_gt_in_text(final_text, gt) if gt else set()
            if gt:
                reward += 2.5 * len(verified) / len(gt)  # GT分
            if unfinished:
                reward -= 0.5  # 未完成扣分
            reward -= rep_penalty(final_text if final_text else answer)
            rewards[idx] = max(min(reward, 3.0), -3.0)  # 总分Clip
    return rewards


# ================================ 工具与 Reward = End ================================
def rl_train_epoch(
    epoch: int,
    loader: DataLoader,
    iters: int,
    rollout_engine: RolloutEngine,
    ref_model: torch.nn.Module,
    reward_model: Optional[LMForRewardModel] = None,
    start_step: int = 0,
    wandb: Optional[Any] = None,
    use_sglang: bool = False,
) -> None:
    """Agent RL 一个 epoch：多轮采样 → 打包成右侧 padding 张量 → 组内优势 → GRPO / CISPO 更新。

    依赖模块级 model / tokenizer / args / lm_config / autocast_ctx / optimizer / scheduler。
    张量记号: N = B·G 条轨迹，L = 本批最长轨迹长度（≤ max_total_len）。

    Args:
        loader: 产出 {'messages': ..., 'tools': ..., 'gt': ...}（见 collate_fn）。
        iters: 本 epoch 总步数（含续训跳过的步）。
        ref_model: 冻结的参考模型。
        start_step: 本 epoch 已完成的步数。
        wandb: swanlab 模块或 None。
        use_sglang: 目前未使用。
    """
    for step, batch in enumerate(loader, start=start_step + 1):
        messages_batch = batch["messages"]
        tools_batch = batch["tools"]
        gt_batch = batch["gt"]

        with torch.no_grad():
            (
                completions,
                contexts,
                prompt_ids_batch,
                response_ids_batch,
                response_masks_batch,
                response_old_logps_batch,
                turn_outputs_batch,
                unfinished_batch,
            ) = rollout_batch(
                rollout_engine,
                tokenizer,
                messages_batch,
                tools_batch,
                args.num_generations,
                max_turns=3,
                max_new_tokens=args.max_gen_len,
                thinking_ratio=args.thinking_ratio,
                device=args.device,
            )

        prompts = [
            cast(
                str,
                tokenizer.apply_chat_template(
                    m, tokenize=False, add_generation_prompt=True, tools=t
                ),
            )
            for m, t in zip(messages_batch, tools_batch)
        ]
        packed_samples = []
        for p, r, m, old_lp in zip(
            prompt_ids_batch,
            response_ids_batch,
            response_masks_batch,
            response_old_logps_batch,
        ):
            # old_logps 与 ids[1:] 对齐（prompt 部分填 0）；超过 max_total_len 时保留末尾
            ids = p + r
            mask = [0] * len(p) + m
            old_logps = [0.0] * max(len(p) - 1, 0) + old_lp
            if len(ids) > args.max_total_len:
                ids = ids[-args.max_total_len :]
                mask = mask[-args.max_total_len :]
                old_logps = old_logps[-(len(ids) - 1) :]
            prompt_len = next((i for i, v in enumerate(mask) if v == 1), len(mask))
            packed_samples.append((ids, mask, prompt_len, old_logps))
        # 右侧 padding 打包: input_ids / full_response_masks / full_mask 为 [N, L]，old_per_token_logps 为 [N, L-1]
        seq_lens = torch.tensor(
            [len(ids) for ids, _, _, _ in packed_samples], device=args.device
        )
        max_len = cast(int, seq_lens.max().item())
        input_ids = torch.tensor(
            [
                ids + [tokenizer.pad_token_id] * (max_len - len(ids))
                for ids, _, _, _ in packed_samples
            ],
            device=args.device,
        )
        prompt_lens = torch.tensor(
            [prompt_len for _, _, prompt_len, _ in packed_samples], device=args.device
        )
        full_response_masks = torch.tensor(
            [mask + [0] * (max_len - len(mask)) for _, mask, _, _ in packed_samples],
            device=args.device,
            dtype=torch.float32,
        )
        old_per_token_logps = torch.tensor(
            [
                old_logps + [0.0] * ((max_len - 1) - len(old_logps))
                for _, _, _, old_logps in packed_samples
            ],
            device=args.device,
            dtype=torch.float32,
        )
        full_mask = (
            torch.arange(max_len, device=args.device).unsqueeze(0)
            < seq_lens.unsqueeze(1)
        ).long()

        rewards = calculate_rewards(
            prompts,
            completions,
            gt_batch,
            tools_batch,
            args.num_generations,
            reward_model,
            device=args.device,
            turn_outputs_batch=turn_outputs_batch,
            unfinished_batch=unfinished_batch,
        )

        with autocast_ctx:
            res = model(input_ids, attention_mask=full_mask)
            aux_loss = (
                res.aux_loss
                if lm_config.use_moe
                else torch.tensor(0.0, device=args.device)
            )
            logits = res.logits[:, :-1, :]  # [N, L-1, V]
            per_token_logps = (
                F.log_softmax(logits, dim=-1)
                .gather(2, input_ids[:, 1:].unsqueeze(-1))
                .squeeze(-1)
            )  # [N, L-1]

        with torch.no_grad():
            ref_per_token_logps = compute_per_token_logps(
                ref_model, input_ids, input_ids.size(1) - 1, attention_mask=full_mask
            )

        # [N, L-1]，与 log π 对齐的 loss 掩码
        completion_mask = full_response_masks[:, 1:]
        # 按第一个 EOS 截断。rollout_single 已把 EOS 的 mask 置 0，所以当前流程里 is_eos 恒为 False，
        # EOS 本身也不参与训练
        is_eos = (input_ids[:, 1:] == tokenizer.eos_token_id) & completion_mask.bool()
        eos_idx = torch.full(
            (completion_mask.size(0),),
            completion_mask.size(1) - 1,
            device=args.device,
            dtype=torch.long,
        )
        has_eos = is_eos.any(dim=1)
        eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
        pos = torch.arange(completion_mask.size(1), device=args.device).unsqueeze(0)
        completion_mask = completion_mask * (pos <= eos_idx.unsqueeze(1)).float()
        token_counts = completion_mask.sum(dim=1)
        valid_rows = token_counts > 0

        if args.debug_mode and is_main_process() and step % args.debug_interval == 0:
            for i in range(len(messages_batch)):
                Logger(f"[DEBUG] step={step}, gt[{i}]: {repr(gt_batch[i])}")
                Logger("-" * 100)
                for j in range(args.num_generations):
                    idx = i * args.num_generations + j
                    plen, slen = prompt_lens[idx].item(), seq_lens[idx].item()
                    Logger(f"{'=' * 30} [DEBUG] gen[{i}][{j}] CONTEXT_BEGIN {'=' * 30}")
                    Logger(contexts[idx])
                    Logger(f"{'=' * 31} [DEBUG] gen[{i}][{j}] CONTEXT_END {'=' * 31}")
                    Logger(f"[DEBUG] gen[{i}][{j}] prompt_len={plen}, seq_len={slen}")
                    tokens = input_ids[idx, plen:slen].tolist()
                    text = tokenizer.decode(tokens, skip_special_tokens=False)
                    Logger(
                        f"{'=' * 28} [DEBUG] gen[{i}][{j}] COMPLETION_BEGIN [{plen}:{slen}] {'=' * 28}"
                    )
                    Logger(text)
                    Logger(
                        f"{'=' * 29} [DEBUG] gen[{i}][{j}] COMPLETION_END {'=' * 29}"
                    )
                    Logger(f"[DEBUG] gen[{i}][{j}] reward={rewards[idx].item():.4f}")
                    Logger("=" * 100)

        # 组内归一化优势: [N]
        grouped_rewards = rewards.view(-1, args.num_generations)
        mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)
        std_r = grouped_rewards.std(dim=1, unbiased=False).repeat_interleave(
            args.num_generations
        )
        advantages = (rewards - mean_r) / (std_r + 1e-4)

        # 逐 token KL 估计 u - log u - 1（u = π_ref / π_θ）和 cispo / grpo 损失: [N, L-1]
        kl_div = ref_per_token_logps - per_token_logps
        per_token_kl = torch.exp(kl_div) - kl_div - 1
        ratio = torch.exp(per_token_logps - old_per_token_logps)
        if args.loss_type == "cispo":
            clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()
            per_token_loss = -(
                clamped_ratio * advantages.unsqueeze(1) * per_token_logps
                - args.beta * per_token_kl
            )
        else:
            clipped_ratio = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)
            per_token_loss1 = ratio * advantages.unsqueeze(1)
            per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
            per_token_loss = -(
                torch.min(per_token_loss1, per_token_loss2) - args.beta * per_token_kl
            )
        # 只在有有效 token 的轨迹上平均；全部无效时取与计算图相连的 0
        policy_loss = (
            (
                (per_token_loss * completion_mask).sum(dim=1)[valid_rows]
                / token_counts[valid_rows].clamp(min=1)
            ).mean()
            if valid_rows.any()
            else per_token_loss.sum() * 0.0
        )
        loss = (policy_loss + aux_loss) / args.accumulation_steps
        # NOTE(review): 没有 GradScaler；--dtype float16 时梯度可能下溢（未实测）。
        loss.backward()

        if step % args.accumulation_steps == 0 or step == iters:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if step % args.log_interval == 0 or step == iters:
            pl = loss.item() * args.accumulation_steps
            ar = rewards.mean().item()
            al = token_counts.float().mean().item()
            # NOTE(review): 记录的 KL 是 mean(log π_ref - log π_θ)，符号与 KL(π_θ‖π_ref) 的样本估计相反（只影响日志）。
            kl = (
                (ref_per_token_logps - per_token_logps) * completion_mask
            ).sum().item() / max(token_counts.sum().item(), 1)
            gs = grouped_rewards.std(dim=1, unbiased=False).mean().item()
            am, ast = advantages.mean().item(), advantages.std().item()
            lr = optimizer.param_groups[0]["lr"]
            Logger(
                f"Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}), Reward:{ar:.4f}, KL:{kl:.4f}, GrpStd:{gs:.4f}, AdvStd:{ast:.4f}, Loss:{pl:.4f}, AvgLen:{al:.2f}, AdvMean:{am:.4f}, LR:{lr:.8f}"
            )
            if wandb and is_main_process():
                wandb.log(
                    {
                        "reward": ar,
                        "kl_ref": kl,
                        "group_reward_std": gs,
                        "advantages_std": ast,
                        "policy_loss": pl,
                        "avg_response_len": al,
                        "advantages_mean": am,
                        "learning_rate": lr,
                    }
                )

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = "_moe" if lm_config.use_moe else ""
            ckp = f"{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth"
            raw_model = (
                model.module if isinstance(model, DistributedDataParallel) else model
            )
            raw_model = getattr(raw_model, "_orig_mod", raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(
                lm_config,
                weight=args.save_weight,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                step=step,
                wandb=wandb,
                save_dir="../checkpoints",
                scheduler=scheduler,
            )
            model.train()
            del state_dict

        if step % args.save_interval == 0 or step == iters:
            rollout_engine.update_policy(model)

        del per_token_logps, ref_per_token_logps
        del (
            completions,
            rewards,
            grouped_rewards,
            mean_r,
            std_r,
            advantages,
            completion_mask,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind Agent RL")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument("--save_weight", default="agent", type=str, help="保存权重名称")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=3e-7, help="学习率")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="训练设备",
    )
    parser.add_argument(
        "--dtype", type=str, default="bfloat16", help="数据类型 bfloat16/float16"
    )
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
    parser.add_argument("--hidden_size", default=768, type=int, help="模型隐藏层维度")
    parser.add_argument("--num_hidden_layers", default=8, type=int, help="模型层数")
    parser.add_argument(
        "--use_moe", default=0, type=int, choices=[0, 1], help="是否使用MoE"
    )
    parser.add_argument("--max_seq_len", default=1024, type=int, help="最大序列长度")
    parser.add_argument("--max_gen_len", type=int, default=768, help="单次最大生成长度")
    parser.add_argument(
        "--max_total_len", type=int, default=2500, help="训练侧最终总长度上界"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="../dataset/agent_rl.jsonl",
        help="训练数据路径",
    )
    parser.add_argument(
        "--num_generations", type=int, default=4, help="每个prompt生成数量"
    )
    parser.add_argument("--beta", type=float, default=0.1, help="KL散度惩罚系数")
    parser.add_argument(
        "--loss_type",
        type=str,
        default="cispo",
        choices=["grpo", "cispo"],
        help="loss类型",
    )
    parser.add_argument(
        "--epsilon", type=float, default=0.2, help="GRPO的PPO clip epsilon"
    )
    parser.add_argument("--epsilon_high", type=float, default=5.0, help="epsilon上界")
    parser.add_argument(
        "--from_weight", default="full_sft", type=str, help="加载预训练权重名称"
    )
    parser.add_argument(
        "--from_resume",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否从checkpoint恢复",
    )
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb记录")
    parser.add_argument(
        "--wandb_project", type=str, default="MiniMind-Agent-RL", help="wandb项目名称"
    )
    parser.add_argument(
        "--use_compile",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否使用torch.compile",
    )
    parser.add_argument("--debug_mode", action="store_true", help="调试模式")
    parser.add_argument("--debug_interval", type=int, default=20, help="调试日志间隔")
    parser.add_argument(
        "--thinking_ratio",
        type=float,
        default=0.1,
        help="按概率开启thinking（0.0~1.0）",
    )
    parser.add_argument(
        "--reward_model_path",
        type=str,
        default="../../internlm2-1_8b-reward",
        help="Reward模型路径",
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
        default="./sglang_ckpt_agent",
        help="SGLang共享存储路径",
    )
    args = parser.parse_args()

    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        max_seq_len=args.max_seq_len + args.max_gen_len,
        use_moe=bool(args.use_moe),
    )
    ckp_data = (
        lm_checkpoint(lm_config, weight=args.save_weight, save_dir="../checkpoints")
        if args.from_resume == 1
        else None
    )

    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = (
        nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    )

    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb

        wandb_id = ckp_data.get("wandb_id") if ckp_data else None
        resume = "must" if wandb_id else None
        wandb.init(
            project=args.wandb_project,
            name=f"Agent-RL-E{args.epochs}-B{args.batch_size}-LR{args.learning_rate}",
            id=wandb_id,
            resume=resume,
        )

    model: torch.nn.Module  # 之后会被 torch.compile / DDP 包装替换
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)

    ref_model, _ = init_model(lm_config, args.from_weight, device=args.device)
    ref_model = ref_model.eval().requires_grad_(False)

    reward_model = LMForRewardModel(
        args.reward_model_path, device=args.device, dtype=torch.float16
    )
    Logger(f"Loaded reward model from {args.reward_model_path}")
    # Rollout引擎
    rollout_engine = create_rollout_engine(
        engine_type=args.rollout_engine,
        policy_model=model,
        tokenizer=tokenizer,
        device=args.device,
        autocast_ctx=autocast_ctx,
        sglang_base_url=args.sglang_base_url,
        sglang_model_path=args.sglang_model_path,
        sglang_shared_path=args.sglang_shared_path,
    )
    train_ds = AgentRLDataset(
        args.data_path, tokenizer, max_length=lm_config.max_seq_len
    )
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, list]:
        """把样本字典列表转成列字典，保持嵌套列表原样（不做张量化）。"""
        return {
            "messages": [b["messages"] for b in batch],
            "tools": [b["tools"] for b in batch],
            "gt": [b["gt"] for b in batch],
        }

    loader_for_count = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=train_sampler,
        collate_fn=collate_fn,
    )
    iters = len(loader_for_count)
    total_optimizer_steps = math.ceil(iters / args.accumulation_steps) * args.epochs
    scheduler = CosineAnnealingLR(
        optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10
    )

    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data["model"])
        optimizer.load_state_dict(ckp_data["optimizer"])
        scheduler.load_state_dict(ckp_data["scheduler"])
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)

    if args.use_compile == 1:
        model = cast(torch.nn.Module, torch.compile(model))
        Logger("torch.compile enabled")
    if dist.is_initialized():
        # 同 train_ppo：RoPE buffer 各 rank 一致，每步广播纯属浪费
        model = DistributedDataParallel(
            model, device_ids=[local_rank], broadcast_buffers=False
        )
    rollout_engine.update_policy(model)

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
            collate_fn=collate_fn,
        )
        if skip > 0:
            Logger(f"Epoch [{epoch+1}/{args.epochs}]: skip {start_step} steps")
            rl_train_epoch(
                epoch,
                loader,
                len(loader) + skip,
                rollout_engine,
                ref_model,
                reward_model,
                start_step,
                wandb,
                use_sglang=(args.rollout_engine == "sglang"),
            )
        else:
            rl_train_epoch(
                epoch,
                loader,
                len(loader),
                rollout_engine,
                ref_model,
                reward_model,
                0,
                wandb,
                use_sglang=(args.rollout_engine == "sglang"),
            )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
