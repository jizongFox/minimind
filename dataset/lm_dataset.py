"""训练数据集：预训练文本、监督对话（SFT）、DPO 偏好对、在线 RL 的 prompt、Agent RL 对话。

token 约定见 model/tokenizer_config.json: pad=<|endoftext|>(0)，bos=<|im_start|>(1)，eos=<|im_end|>(2)，
右侧 padding。监督标签与 input_ids 对齐、这里不做移位；-100 表示该位置不计损失。
"""

from torch.utils.data import Dataset
import torch
import json
import os
import random
from typing import TYPE_CHECKING, Any, Optional, cast
from datasets import load_dataset, Features, Sequence, Value
from jaxtyping import Int
from torch import Tensor

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def pre_processing_chat(
    conversations: list[dict[str, Any]], add_system_ratio: float = 0.2
) -> list[dict[str, Any]]:
    """以 add_system_ratio 的概率给没有 system 的对话前插一条随机 system 提示。

    含 tools 的对话原样返回。添加时返回新列表，否则返回传入的同一个列表对象。
    """
    # tool use 数据完整保留不做处理
    if any(conv.get("tools") for conv in conversations):
        return conversations

    SYSTEM_PROMPTS = [
        "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
        "你是minimind，一个小巧但有用的语言模型。",
        "你是一个专业的AI助手，请提供有价值的回答。",
        "你是minimind，请尽力帮助用户解决问题。",
        "你是一个可靠的AI，请给出准确的回答。",
        "You are a helpful AI assistant.",
        "You are minimind, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are minimind, a small but useful language model.",
    ]
    # 概率性添加system
    if conversations[0].get("role") != "system":
        if random.random() < add_system_ratio:
            return [
                {"role": "system", "content": random.choice(SYSTEM_PROMPTS)}
            ] + conversations
    return conversations


def post_processing_chat(
    prompt_content: str,
    empty_think_ratio: float = 0.2,
    remove_empty_think: Optional[bool] = None,
) -> str:
    """删除渲染结果里的全部空思考块 "<think>\\n\\n</think>\\n\\n"。

    Args:
        prompt_content: chat template 渲染出的字符串。
        empty_think_ratio: remove_empty_think 为 None 时，保留空思考块的概率。
        remove_empty_think: True / False 强制删除或保留；None 表示随机决定（仅当存在空块时抽样）。
    """
    # 以80%概率移除空思考标签
    if "<think>\n\n</think>\n\n" in prompt_content:
        if remove_empty_think is None:
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            prompt_content = prompt_content.replace("<think>\n\n</think>\n\n", "")
    return prompt_content


class PretrainDataset(Dataset):
    """纯文本预训练样本: [BOS] + 文本 token + [EOS]，右侧 pad 到 max_length。"""

    def __init__(
        self,
        data_path: str,
        tokenizer: "PreTrainedTokenizerBase",
        max_length: int = 512,
    ) -> None:
        """data_path 是每行含 "text" 字段的 JSONL；max_length 是含 BOS / EOS 的定长。"""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset("json", data_files=data_path, split="train")

    def __len__(self) -> int:
        """样本数。"""
        return len(self.samples)

    def __getitem__(
        self, index: int
    ) -> tuple[Int[Tensor, " max_length"], Int[Tensor, " max_length"]]:
        """
        Returns:
            (input_ids, labels)，各 [max_length]，int64。labels 是 input_ids 的副本，
            pad 位置置 -100（按 token 值判断，正文里出现的 pad token 也会被忽略）。
        """
        sample = self.samples[index]
        tokens = self.tokenizer(
            str(sample["text"]),
            add_special_tokens=False,
            max_length=self.max_length - 2,
            truncation=True,
        ).input_ids  # 给 BOS / EOS 留 2 位
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        input_ids = tokens + [self.tokenizer.pad_token_id] * (
            self.max_length - len(tokens)
        )
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, labels


class SFTDataset(Dataset):
    """多轮对话监督样本：套 chat template 后只在 assistant 回复上计损失。

    assistant 段以 bos_id = tokenize("<|im_start|>assistant\\n") 开头、以 eos_id = tokenize("<|im_end|>\\n")
    结束；监督区间是开头标记之后到结束标记（含），即 think 块、回复正文、tool_call 和 EOS。
    """

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: "PreTrainedTokenizerBase",
        max_length: int = 1024,
    ) -> None:
        """读取 {"conversations": [...]} 格式的 JSONL，并预先分词两个边界标记。"""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        features = Features(
            {
                "conversations": [
                    {
                        "role": Value("string"),
                        "content": Value("string"),
                        "reasoning_content": Value("string"),
                        "tools": Value("string"),
                        "tool_calls": Value("string"),
                    }
                ]
            }
        )
        self.samples = load_dataset(
            "json", data_files=jsonl_path, split="train", features=features
        )
        self.bos_id = tokenizer(
            f"{tokenizer.bos_token}assistant\n", add_special_tokens=False
        ).input_ids
        self.eos_id = tokenizer(
            f"{tokenizer.eos_token}\n", add_special_tokens=False
        ).input_ids

    def __len__(self) -> int:
        """样本数。"""
        return len(self.samples)

    def create_chat_prompt(self, conversations: list[dict[str, Any]]) -> str:
        """解析 JSON 字符串形式的 tools / tool_calls 后，用 chat template 渲染整段对话（不加生成前缀）。"""
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = (
                    json.loads(message["tools"])
                    if isinstance(message["tools"], str)
                    else message["tools"]
                )
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return cast(
            str,
            self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, tools=tools
            ),
        )

    def generate_labels(self, input_ids: list[int]) -> list[int]:
        """
        Args:
            input_ids: 长度 max_length 的 token 列表（已右侧 pad）。

        Returns:
            等长标签列表：assistant 监督区间内等于原 token，其余为 -100。
            找不到结束标记（回复被截断）时监督到序列末尾。
        """
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i : i + len(self.bos_id)] == self.bos_id:
                # start: 回复的第一个 token；end: 结束标记起始下标（找不到则为 len(input_ids)）
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end : end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(
        self, index: int
    ) -> tuple[Int[Tensor, " max_length"], Int[Tensor, " max_length"]]:
        """
        随机加 system、随机删空思考块后分词，截断并右侧 pad。

        Returns:
            (input_ids, labels)，各 [max_length]，int64；labels 见 generate_labels。
        """
        sample = self.samples[index]
        conversations = pre_processing_chat(sample["conversations"])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        input_ids = self.tokenizer(prompt).input_ids[: self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        # # === 调试打印 ===
        # print(f"\n--- Sample {index} ---")
        # for i, (x, y) in enumerate(zip(input_ids[:-1], labels[1:])):
        #     print(f"{i:3d}: X={self.tokenizer.decode([x])!r:16s} ---> Y={self.tokenizer.decode([input_ids[i+1]])!r:16s} label={y}")
        # # ================
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(
            labels, dtype=torch.long
        )


class DPODataset(Dataset):
    """DPO 偏好对：同一样本给出 chosen 与 rejected 两段完整对话，各自定长并带 assistant 掩码。"""

    def __init__(
        self,
        file_path: str,
        tokenizer: "PreTrainedTokenizerBase",
        max_length: int = 4096,
    ) -> None:
        """读取 {"chosen": [...], "rejected": [...]} 格式的 JSONL。self.padding 目前未使用。"""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        )
        self.bos_id = tokenizer(
            f"{tokenizer.bos_token}assistant\n", add_special_tokens=False
        ).input_ids
        self.eos_id = tokenizer(
            f"{tokenizer.eos_token}\n", add_special_tokens=False
        ).input_ids
        self.samples = load_dataset("json", data_files=file_path, split="train")

    def __len__(self) -> int:
        """样本数。"""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Int[Tensor, " seq"]]:
        """
        Returns:
            键 x_chosen / y_chosen / mask_chosen / x_rejected / y_rejected / mask_rejected，
            各 [max_length - 1]，int64:
                x = ids[:-1]（模型输入），y = ids[1:]（下一个 token），
                mask = loss_mask[1:]（y 属于 assistant 回复时为 1）。
            chosen 与 rejected 共用同一次"是否删除空思考块"的抽样。
        """
        sample = self.samples[index]
        chosen = sample["chosen"]  # 是一个 list，里面包含若干 {role, content}
        rejected = sample["rejected"]  # 同上
        chosen_prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                chosen, tokenize=False, add_generation_prompt=False
            ),
        )

        rejected_prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                rejected, tokenize=False, add_generation_prompt=False
            ),
        )
        remove_empty_think = random.random() > 0.2
        chosen_prompt = post_processing_chat(
            chosen_prompt, remove_empty_think=remove_empty_think
        )
        rejected_prompt = post_processing_chat(
            rejected_prompt, remove_empty_think=remove_empty_think
        )
        chosen_encoding = self.tokenizer(
            chosen_prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
        )
        rejected_encoding = self.tokenizer(
            rejected_prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
        )

        chosen_input_ids = chosen_encoding["input_ids"]
        chosen_loss_mask = self.generate_loss_mask(chosen_input_ids)

        rejected_input_ids = rejected_encoding["input_ids"]
        rejected_loss_mask = self.generate_loss_mask(rejected_input_ids)
        # 这里就完成移位（与 PretrainDataset / SFTDataset 不同）: x[t] 预测 y[t] = ids[t+1]
        x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
        y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
        mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)
        x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
        y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
        mask_rejected = torch.tensor(rejected_loss_mask[1:], dtype=torch.long)

        return {
            "x_chosen": x_chosen,
            "y_chosen": y_chosen,
            "mask_chosen": mask_chosen,
            "x_rejected": x_rejected,
            "y_rejected": y_rejected,
            "mask_rejected": mask_rejected,
        }

    def generate_loss_mask(self, input_ids: list[int]) -> list[int]:
        """与 SFTDataset.generate_labels 同样的区间扫描，返回等长 0 / 1 掩码（覆盖所有 assistant 轮次）。"""
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i : i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end : end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask


class RLAIFDataset(Dataset):
    """在线 RL（PPO / GRPO）的 prompt：丢掉每条对话的最后一条消息，拼上 assistant 生成前缀。"""

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: "PreTrainedTokenizerBase",
        max_length: int = 1024,
        thinking_ratio: float = 0.5,
    ) -> None:
        """max_length 只保存、不在这里截断（由训练脚本截断）；bos_id / eos_id 目前未使用。"""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.thinking_ratio = thinking_ratio  # 按概率开启 thinking
        self.samples = load_dataset("json", data_files=jsonl_path, split="train")
        self.bos_id = tokenizer(
            f"{tokenizer.bos_token}assistant", add_special_tokens=False
        ).input_ids
        self.eos_id = tokenizer(
            f"{tokenizer.eos_token}", add_special_tokens=False
        ).input_ids

    def __len__(self) -> int:
        """样本数。"""
        return len(self.samples)

    def create_chat_prompt(self, conversations: list[dict[str, Any]]) -> str:
        """随机加 system，以 thinking_ratio 概率开启 thinking，渲染 conversations[:-1] 加生成前缀。

        开启时生成前缀以 "<think>\\n" 结尾；否则以空思考块结尾。
        """
        conversations = pre_processing_chat(conversations)
        use_thinking = random.random() < self.thinking_ratio
        return cast(
            str,
            self.tokenizer.apply_chat_template(
                conversations[:-1],
                tokenize=False,
                open_thinking=use_thinking,
                add_generation_prompt=True,
            ),
        )

    def __getitem__(self, index: int) -> dict[str, str]:
        """返回 {'prompt': 渲染好的字符串, 'answer': ''}；分词在训练循环里做。"""
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample["conversations"])

        return {"prompt": prompt, "answer": ""}


class AgentRLDataset(Dataset):
    """Agent RL 样本 {"conversations": [...], "gt": [...]}，整个 JSONL 读入内存。"""

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: "PreTrainedTokenizerBase",
        max_length: int = 1024,
    ) -> None:
        """tokenizer 与 max_length 只保存，这里不使用。"""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))

    def __len__(self) -> int:
        """样本数。"""
        return len(self.samples)

    def parse_conversations(
        self, conversations: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]]]:
        """返回 (去掉最后一条的消息副本列表, tools)。tools 取自带 tools 字段的 system 消息，JSON 字符串会解析。"""
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = (
                    json.loads(message["tools"])
                    if isinstance(message["tools"], str)
                    else message["tools"]
                )
            messages.append(message)
        return messages[:-1], tools

    def __getitem__(self, index: int) -> dict[str, Any]:
        """返回 {'messages': prompt 消息列表, 'tools': 工具 schema 列表或 None, 'gt': 标准答案列表}。"""
        sample = self.samples[index]
        messages, tools = self.parse_conversations(sample["conversations"])
        return {"messages": messages, "tools": tools, "gt": sample["gt"]}


if __name__ == "__main__":
    pass
