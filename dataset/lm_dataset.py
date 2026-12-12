from torch.utils.data import Dataset
import torch
import json
import os
import random
from datasets import load_dataset, Features, Sequence, Value
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jaxtyping import Int64
    from torch import Tensor
    from transformers import PreTrainedTokenizerBase

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def pre_processing_chat(conversations: list[dict[str, Any]], add_system_ratio: float = 0.2) -> list[dict[str, Any]]:
    """Optionally prepend a random system message to a nonempty chat without tools."""
    # tool use 数据完整保留不做处理
    if any(conv.get('tools') for conv in conversations): return conversations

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
        "You are minimind, a small but useful language model."
    ]
    # 仅对无工具且首条不是 system 的对话抽样。每个候选提示被加入的概率为 add_system_ratio / 10。
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations

def post_processing_chat(prompt_content: str, empty_think_ratio: float = 0.2, remove_empty_think: bool | None = None) -> str:
    """Remove exact empty think blocks by override or retain them with the given probability."""
    # 未指定覆盖值时，整条文本共享一次随机决定，默认约 80% 的概率移除全部空标记。
    if '<think>\n\n</think>\n\n' in prompt_content:
        if remove_empty_think is None:
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content

class PretrainDataset(Dataset):
    """Pack each text into L=max_length positions for next-token prediction.

    After collation the model shifts [B,L] labels once to score L-1 targets.
    """
    def __init__(self, data_path: str, tokenizer: 'PreTrainedTokenizerBase', max_length: int = 512) -> None:
        """Load JSON text rows and reserve two positions for BOS and EOS."""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset('json', data_files=data_path, split='train')

    def __len__(self) -> int:
        """Return the number of text rows."""
        return len(self.samples)

    def __getitem__(self, index: int) -> 'tuple[Int64[Tensor, "seq"], Int64[Tensor, "seq"]]':
        """Return CPU IDs and unshifted labels, both (max_length,), with pad IDs masked to -100 in labels."""
        sample = self.samples[index]
        # 正文 n ≤ L-2，右侧补 L-n-2 个位置。按 ID 屏蔽标签，要求 pad 与要监督的 EOS 可区分。
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False, max_length=self.max_length - 2, truncation=True).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, labels


class SFTDataset(Dataset):
    """Supervise assistant spans in fixed-length token rows.

    The model sees the conversation prefix even where labels are -100.
    The ignored targets contribute no direct cross-entropy term.
    """
    def __init__(self, jsonl_path: str, tokenizer: 'PreTrainedTokenizerBase', max_length: int = 1024) -> None:
        """Load chat rows and tokenize the assistant start and end delimiters."""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        features = Features({'conversations': [{'role': Value('string'), 'content': Value('string'), 'reasoning_content': Value('string'), 'tools': Value('string'), 'tool_calls': Value('string')}]})
        self.samples = load_dataset('json', data_files=jsonl_path, split='train', features=features)
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def __len__(self) -> int:
        """Return the number of supervised chats."""
        return len(self.samples)

    def create_chat_prompt(self, conversations: list[dict[str, Any]]) -> str:
        """Render a full chat after decoding JSON tool schemas and calls in message copies."""
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools
        )

    def generate_labels(self, input_ids: list[int]) -> list[int]:
        """Copy assistant-span IDs, including the end delimiter, into same-length labels.

        Other positions are -100. The dataset supplies max_length IDs. An
        unterminated assistant span can supervise through the end of the row.
        """
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                # 监督半开区间 [开头标记之后, 结束标记之后)，多 token 的结束标记也属于目标。
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index: int) -> 'tuple[Int64[Tensor, "seq"], Int64[Tensor, "seq"]]':
        """Render, truncate, and pad a chat into CPU IDs and unshifted labels (max_length,)."""
        sample = self.samples[index]
        conversations = pre_processing_chat(sample['conversations'])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        # 截断和右填充先固定长度，再扫描整行。labels[t] 在模型内部与位置 t-1 的预测配对。
        labels = self.generate_labels(input_ids)
        # # === 调试打印 ===
        # print(f"\n--- Sample {index} ---")
        # for i, (x, y) in enumerate(zip(input_ids[:-1], labels[1:])):
        #     print(f"{i:3d}: X={self.tokenizer.decode([x])!r:16s} ---> Y={self.tokenizer.decode([input_ids[i+1]])!r:16s} label={y}")
        # # ================
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class DPODataset(Dataset):
    """Pair chosen and rejected answers with separate next-token masks.

    Each side yields L-1 likelihood terms from L tokens. Masked positions
    retain valid target IDs so the trainer can gather before masking.
    """
    def __init__(self, file_path: str, tokenizer: 'PreTrainedTokenizerBase', max_length: int = 4096) -> None:
        """Load chosen/rejected chat pairs and cache assistant delimiter IDs."""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids
        self.samples = load_dataset('json', data_files=file_path, split='train')

    def __len__(self) -> int:
        """Return the number of preference pairs."""
        return len(self.samples)

    def __getitem__(self, index: int) -> 'dict[str, Int64[Tensor, "shifted_seq"]]':
        """Return x, y and mask keys for chosen and rejected, each (max_length - 1,) on CPU.

        Both chats share the empty-think decision. Targets and their 0/1
        supervision masks are shifted one position ahead of the input IDs.
        """
        sample = self.samples[index]
        chosen = sample['chosen']  # 是一个 list，里面包含若干 {role, content}
        rejected = sample['rejected']  # 同上
        chosen_prompt = self.tokenizer.apply_chat_template(
            chosen, tokenize=False, add_generation_prompt=False
        )

        rejected_prompt = self.tokenizer.apply_chat_template(
            rejected, tokenize=False, add_generation_prompt=False
        )
        remove_empty_think = random.random() > 0.2
        chosen_prompt = post_processing_chat(chosen_prompt, remove_empty_think=remove_empty_think)
        rejected_prompt = post_processing_chat(rejected_prompt, remove_empty_think=remove_empty_think)
        chosen_encoding = self.tokenizer(
            chosen_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )
        rejected_encoding = self.tokenizer(
            rejected_prompt, truncation=True, max_length=self.max_length, padding='max_length'
        )

        chosen_input_ids = chosen_encoding['input_ids']
        chosen_loss_mask = self.generate_loss_mask(chosen_input_ids)

        rejected_input_ids = rejected_encoding['input_ids']
        rejected_loss_mask = self.generate_loss_mask(rejected_input_ids)
        # 每侧 x[t]=id[t]，y[t]=id[t+1]，mask[t] 标记 y[t] 是否计分。训练器直接对齐这三列。
        x_chosen = torch.tensor(chosen_input_ids[:-1], dtype=torch.long)
        y_chosen = torch.tensor(chosen_input_ids[1:], dtype=torch.long)
        mask_chosen = torch.tensor(chosen_loss_mask[1:], dtype=torch.long)
        x_rejected = torch.tensor(rejected_input_ids[:-1], dtype=torch.long)
        y_rejected = torch.tensor(rejected_input_ids[1:], dtype=torch.long)
        mask_rejected = torch.tensor(rejected_loss_mask[1:], dtype=torch.long)

        return {
            'x_chosen': x_chosen,
            'y_chosen': y_chosen,
            'mask_chosen': mask_chosen,
            'x_rejected': x_rejected,
            'y_rejected': y_rejected,
            'mask_rejected': mask_rejected
        }

    def generate_loss_mask(self, input_ids: list[int]) -> list[int]:
        """Mark assistant spans and end delimiters in a same-length 0/1 list."""
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    # 记录未移位的目标位置，包括结束标记。截断时最远到 max_length-1。
                    loss_mask[j] = 1
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask


class RLAIFDataset(Dataset):
    """Sample a generation prefix per example and defer length control to rollout."""
    def __init__(self, jsonl_path: str, tokenizer: 'PreTrainedTokenizerBase', max_length: int = 1024, thinking_ratio: float = 0.5) -> None:
        """Load RL chats and store the probability of opening a thinking block."""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.thinking_ratio = thinking_ratio  # 按概率开启 thinking
        self.samples = load_dataset('json', data_files=jsonl_path, split='train')
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}', add_special_tokens=False).input_ids

    def __len__(self) -> int:
        """Return the number of RL chats."""
        return len(self.samples)

    def create_chat_prompt(self, conversations: list[dict[str, Any]]) -> str:
        """Drop the final message and render the history with a generation prefix."""
        conversations = pre_processing_chat(conversations)
        # 每次取样独立抽取一个模板开关。同一提示的多次生成共享此处选定的模式。
        use_thinking = random.random() < self.thinking_ratio
        return self.tokenizer.apply_chat_template(
            conversations[:-1],
            tokenize=False,
            open_thinking=use_thinking,
            add_generation_prompt=True
        )
    def __getitem__(self, index: int) -> dict[str, str]:
        """Return prompt text and an empty answer placeholder for the rollout trainer."""
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample['conversations'])

        return {
            'prompt': prompt,
            'answer': ""
        }

class AgentRLDataset(Dataset):
    """Keep one ragged history, tool list and ground-truth collection per prompt.

    The trainer expands each sample to a group of trajectories before padding.
    """
    def __init__(self, jsonl_path: str, tokenizer: 'PreTrainedTokenizerBase', max_length: int = 1024) -> None:
        """Load agent JSONL rows into memory and retain tokenizer and length settings."""
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))

    def __len__(self) -> int:
        """Return the number of agent examples."""
        return len(self.samples)

    def parse_conversations(self, conversations: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        """Copy history, omit the final message, and extract optional system tool schemas."""
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            messages.append(message)
        return messages[:-1], tools

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return ragged messages, optional tools, and the source ground truth under gt."""
        sample = self.samples[index]
        messages, tools = self.parse_conversations(sample['conversations'])
        return {'messages': messages, 'tools': tools, 'gt': sample['gt']}


if __name__ == "__main__":
    pass
