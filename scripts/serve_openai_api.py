"""OpenAI 兼容的 /v1/chat/completions 服务（端口 8998）。请在 scripts/ 目录下运行。"""

import argparse
import json
import re
import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import time
import torch
import warnings
import uvicorn

from threading import Thread
from queue import Queue
from typing import Any, Iterator, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextStreamer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, load_lora

warnings.filterwarnings("ignore")

app = FastAPI()


def init_model(
    args: argparse.Namespace,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """按 --load_from 加载模型与 tokenizer 并放到全局 device；原生权重从 ../{save_dir}/ 读取。"""
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if os.path.basename(os.path.normpath(args.load_from)) == "model":
        moe_suffix = "_moe" if args.use_moe else ""
        ckp = os.path.join(
            "..", args.save_dir, f"{args.weight}_{args.hidden_size}{moe_suffix}.pth"
        )
        model = MiniMindForCausalLM(
            MiniMindConfig(
                hidden_size=args.hidden_size,
                num_hidden_layers=args.num_hidden_layers,
                # NOTE(review): MiniMind 不读取 max_seq_len，所以 --max_seq_len 没有任何效果。
                max_seq_len=args.max_seq_len,
                use_moe=bool(args.use_moe),
                inference_rope_scaling=args.inference_rope_scaling,
            )
        )
        model.load_state_dict(torch.load(ckp, map_location=device), strict=True)
        if args.lora_weight != "None":
            apply_lora(model, rank=args.lora_rank)
            load_lora(
                model,
                os.path.join(
                    "..",
                    args.save_dir,
                    f"{args.lora_weight}_{args.hidden_size}{moe_suffix}.pth",
                ),
            )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.load_from, trust_remote_code=True
        )
    print(
        f"MiniMind模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M(illion)"
    )
    if torch.device(device).type == "cuda":
        model = model.half()
    return model.eval().to(device), tokenizer


# 请求体。这里用注释而不是 docstring：pydantic 会把类 docstring 写进 OpenAPI schema。
# NOTE(review): chat_template_kwargs 可以省略，但显式传 null 会被校验拒绝（已实测）。
class ChatRequest(BaseModel):
    model: str
    messages: list
    temperature: float = Field(default=0.7, ge=0.0, allow_inf_nan=False)
    top_p: float = 0.92
    max_tokens: int = 8192
    stream: bool = True
    tools: list = Field(default_factory=list)
    open_thinking: bool = False
    chat_template_kwargs: dict = None

    def get_open_thinking(self) -> bool:
        """兼容多种方式开启 thinking"""
        if self.open_thinking:
            return True
        if self.chat_template_kwargs:
            return self.chat_template_kwargs.get(
                "open_thinking", False
            ) or self.chat_template_kwargs.get("enable_thinking", False)
        return False


class CustomStreamer(TextStreamer):
    """把解码出的文本片段放进队列，结束时放 None 作哨兵；跳过 prompt 和 special token。"""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, queue: Queue) -> None:
        """queue 由请求线程消费。"""
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.queue = queue
        self.tokenizer = tokenizer

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        """TextStreamer 回调。"""
        self.queue.put(text)
        if stream_end:
            self.queue.put(None)


def parse_response(
    text: str,
) -> tuple[str, Optional[str], Optional[list[dict[str, Any]]]]:
    """把完整回复拆成 (content, reasoning_content, tool_calls)。

    支持完整的 <think>…</think> 和只有 </think> 两种形式；没有工具调用时 tool_calls 为 None。
    """
    reasoning_content = None
    think_match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if think_match:
        reasoning_content = think_match.group(1).strip()
        text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    elif "</think>" in text:
        parts = text.split("</think>", 1)
        reasoning_content = parts[0].strip()
        text = parts[1].strip() if len(parts) > 1 else ""
    tool_calls = []
    for i, m in enumerate(re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)):
        try:
            call = json.loads(m.strip())
            tool_calls.append(
                {
                    "id": f"call_{int(time.time())}_{i}",
                    "type": "function",
                    "function": {
                        "name": call.get("name", ""),
                        "arguments": json.dumps(
                            call.get("arguments", {}), ensure_ascii=False
                        ),
                    },
                }
            )
        except Exception:
            pass
    if tool_calls:
        text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    return text.strip(), reasoning_content, tool_calls or None


def generate_stream_response(
    messages: list,
    temperature: float,
    top_p: float,
    max_tokens: int,
    tools: Optional[list] = None,
    open_thinking: bool = False,
) -> Iterator[str]:
    """在后台线程生成，把文本切成 OpenAI 风格的增量逐个产出。

    开启 thinking 时，</think> 之前的内容作为 reasoning_content；之后作为 content，其中
    <tool_call>…</tool_call> 整块解析成一个 tool_calls 增量。temperature ≤ 0 时贪心。
    使用全局 model / tokenizer / device。

    Yields:
        {"choices": [...]} 或 {"error": ...} 的 JSON 字符串。
    """
    try:
        new_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            tools=tools or None,
            open_thinking=open_thinking,
        )
        inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)

        queue = Queue()
        streamer = CustomStreamer(tokenizer, queue)

        def _generate() -> None:
            """生成线程入口；异常以 {"error": ...} 放进队列，随后放哨兵 None。"""
            try:
                model.generate(
                    inputs.input_ids,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature,
                    top_p=top_p,
                    attention_mask=inputs.attention_mask,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    streamer=streamer,
                )
            except Exception as e:
                queue.put({"error": str(e)})
                queue.put(None)

        Thread(target=_generate).start()

        pending = ""
        in_tool_call = False
        tool_count = 0
        thinking_ended = not bool(open_thinking)
        strip_newlines = False

        while True:
            text = queue.get()
            if text is None:
                break
            if isinstance(text, dict):
                yield json.dumps(text, ensure_ascii=False)
                continue
            pending += text

            while pending:
                if strip_newlines:
                    pending = pending.lstrip("\n")
                    if not pending:
                        break
                    strip_newlines = False
                if in_tool_call:
                    end = pending.find("</tool_call>")
                    if end < 0:
                        break
                    end += len("</tool_call>")
                    block, pending = pending[:end], pending[end:]
                    _, _, tool_calls = parse_response(block)
                    if tool_calls:
                        call = tool_calls[0]
                        call["index"] = tool_count
                        call["id"] = f"call_{int(time.time())}_{tool_count}"
                        tool_count += 1
                        yield json.dumps(
                            {"choices": [{"delta": {"tool_calls": [call]}}]},
                            ensure_ascii=False,
                        )
                    else:
                        yield json.dumps(
                            {"choices": [{"delta": {"content": block}}]},
                            ensure_ascii=False,
                        )
                    in_tool_call = False
                    continue

                marker = "<tool_call>" if thinking_ended else "</think>"
                field = "content" if thinking_ended else "reasoning_content"
                pos = pending.find(marker)
                if pos < 0:
                    # 缓冲区末尾若是 marker 的前缀，先留着等下一个片段
                    keep = next(
                        (
                            n
                            for n in range(len(marker) - 1, 0, -1)
                            if pending.endswith(marker[:n])
                        ),
                        0,
                    )
                    end = len(pending) - keep
                    if end:
                        yield json.dumps(
                            {"choices": [{"delta": {field: pending[:end]}}]},
                            ensure_ascii=False,
                        )
                        pending = pending[end:]
                    break
                if pos:
                    yield json.dumps(
                        {"choices": [{"delta": {field: pending[:pos]}}]},
                        ensure_ascii=False,
                    )
                pending = pending[pos:]
                if thinking_ended:
                    in_tool_call = True
                else:
                    pending = pending[len(marker) :]
                    thinking_ended = True
                    strip_newlines = True

        if pending:
            field = "content" if thinking_ended else "reasoning_content"
            yield json.dumps(
                {"choices": [{"delta": {field: pending}}]}, ensure_ascii=False
            )
        yield json.dumps(
            {
                "choices": [
                    {
                        "delta": {},
                        "finish_reason": "tool_calls" if tool_count else "stop",
                    }
                ]
            },
            ensure_ascii=False,
        )

    except Exception as e:
        yield json.dumps({"error": str(e)})


# stream=True 返回 SSE（"data: {...}"），否则返回一个 chat.completion 字典。
# 这里不写返回注解和 docstring：FastAPI 会把返回注解当作 response_model，把 docstring 写进 OpenAPI 描述。
@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest):
    try:
        if request.stream:
            return StreamingResponse(
                (
                    f"data: {chunk}\n\n"
                    for chunk in generate_stream_response(
                        messages=request.messages,
                        temperature=request.temperature,
                        top_p=request.top_p,
                        max_tokens=request.max_tokens,
                        tools=request.tools,
                        open_thinking=request.get_open_thinking(),
                    )
                ),
                media_type="text/event-stream",
            )
        else:
            new_prompt = tokenizer.apply_chat_template(
                request.messages,
                tokenize=False,
                add_generation_prompt=True,
                tools=request.tools or None,
                open_thinking=request.get_open_thinking(),
            )
            inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(
                device
            )
            with torch.no_grad():
                generated_ids = model.generate(
                    inputs["input_ids"],
                    max_new_tokens=request.max_tokens,
                    do_sample=request.temperature > 0,
                    attention_mask=inputs["attention_mask"],
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    top_p=request.top_p,
                    temperature=request.temperature,
                )
                answer = tokenizer.decode(
                    generated_ids[0][inputs["input_ids"].shape[1] :],
                    skip_special_tokens=True,
                )
            content, reasoning_content, tool_calls = parse_response(answer)
            message = {"role": "assistant", "content": content}
            if reasoning_content:
                message["reasoning_content"] = reasoning_content
            if tool_calls:
                message["tool_calls"] = tool_calls
            return {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "minimind",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if tool_calls else "stop",
                    }
                ],
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Server for MiniMind")
    parser.add_argument(
        "--load_from",
        default="../model",
        type=str,
        help="模型加载路径（model=原生torch权重，其他路径=transformers格式）",
    )
    parser.add_argument("--save_dir", default="out", type=str, help="模型权重目录")
    parser.add_argument(
        "--weight",
        default="full_sft",
        type=str,
        help="权重名称前缀（pretrain, full_sft, dpo, reason, ppo_actor, grpo, spo）",
    )
    parser.add_argument(
        "--lora_weight",
        default="None",
        type=str,
        help="LoRA权重名称（None表示不使用，可选：lora_identity, lora_medical）",
    )
    parser.add_argument(
        "--lora_rank", default=16, type=int, help="LoRA rank，需与训练时一致（默认16）"
    )
    parser.add_argument("--hidden_size", default=768, type=int, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", default=8, type=int, help="隐藏层数量")
    parser.add_argument("--max_seq_len", default=8192, type=int, help="最大序列长度")
    parser.add_argument(
        "--use_moe",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否使用MoE架构（0=否，1=是）",
    )
    # NOTE(review): 帮助文字写“4倍”，但 MiniMindConfig 里 YaRN 的 factor 是 16。
    parser.add_argument(
        "--inference_rope_scaling",
        default=False,
        action="store_true",
        help="启用RoPE位置编码外推（4倍，仅解决位置编码问题）",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        type=str,
        help="运行设备",
    )
    args = parser.parse_args()
    device = args.device
    model, tokenizer = init_model(args)
    uvicorn.run(app, host="0.0.0.0", port=8998)
