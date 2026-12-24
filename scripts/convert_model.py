"""权重格式转换：原生 torch .pth ↔ Hugging Face 目录（MiniMind 自定义代码或 Qwen3 / Qwen3Moe 结构），
以及 LoRA 合并、chat template 导出。请在 scripts/ 目录下运行；部分函数依赖 __main__ 里定义的全局 lm_config。
"""

import os
import sys
import json

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import transformers
import warnings
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, merge_lora

warnings.filterwarnings("ignore", category=UserWarning)


def convert_torch2transformers_minimind(
    torch_path: str, transformers_path: str, dtype: torch.dtype = torch.float16
) -> None:
    """导出为带自定义代码（trust_remote_code）的 transformers 目录，model_minimind.py 及其相对导入的 utils_*.py 会被一起复制。

    权重以 strict=False 载入后整体转为 dtype。依赖全局 lm_config。
    """
    MiniMindConfig.register_for_auto_class()
    MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    lm_model = MiniMindForCausalLM(lm_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    lm_model = lm_model.to(dtype)  # 转换模型权重精度
    model_params = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    print(f"模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)")
    lm_model.save_pretrained(transformers_path, safe_serialization=False)
    tokenizer = AutoTokenizer.from_pretrained("../model/")
    tokenizer.save_pretrained(transformers_path)
    # ======= transformers-5.0的兼容低版本写法 =======
    if int(transformers.__version__.split(".")[0]) >= 5:
        tokenizer_config_path, config_path = os.path.join(
            transformers_path, "tokenizer_config.json"
        ), os.path.join(transformers_path, "config.json")
        json.dump(
            {
                **json.load(open(tokenizer_config_path, "r", encoding="utf-8")),
                "tokenizer_class": "PreTrainedTokenizerFast",
                "extra_special_tokens": {},
            },
            open(tokenizer_config_path, "w", encoding="utf-8"),
            indent=2,
            ensure_ascii=False,
        )
        config = json.load(open(config_path, "r", encoding="utf-8"))
        config["rope_theta"] = lm_config.rope_theta
        config["rope_scaling"] = None
        del config["rope_parameters"]
        json.dump(
            config,
            open(config_path, "w", encoding="utf-8"),
            indent=2,
            ensure_ascii=False,
        )
    print(f"模型已保存为 Transformers-MiniMind 格式: {transformers_path}")


# QwenForCausalLM/LlamaForCausalLM结构兼容生态
def convert_torch2transformers(
    torch_path: str, transformers_path: str, dtype: torch.dtype = torch.float16
) -> None:
    """导出为 Qwen3 / Qwen3Moe 结构（不需要自定义代码）。依赖全局 lm_config。

    MoE 且 transformers ≥ 5 时，把逐专家权重打包为（E = 专家数，I = moe_intermediate_size，H = hidden_size）:
        gate_up_proj [E, 2I, H]（前 I 行 gate，后 I 行 up），down_proj [E, H, I]
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(torch_path, map_location=device)
    common_config = {
        "vocab_size": lm_config.vocab_size,
        "bos_token_id": lm_config.bos_token_id,
        "eos_token_id": lm_config.eos_token_id,
        "hidden_size": lm_config.hidden_size,
        "intermediate_size": lm_config.intermediate_size,
        "num_hidden_layers": lm_config.num_hidden_layers,
        "num_attention_heads": lm_config.num_attention_heads,
        "num_key_value_heads": lm_config.num_key_value_heads,
        "head_dim": lm_config.hidden_size // lm_config.num_attention_heads,
        "max_position_embeddings": lm_config.max_position_embeddings,
        "rms_norm_eps": lm_config.rms_norm_eps,
        "rope_theta": lm_config.rope_theta,
        "tie_word_embeddings": lm_config.tie_word_embeddings,
    }
    if not lm_config.use_moe:
        qwen_config = Qwen3Config(
            **common_config, use_sliding_window=False, sliding_window=None
        )
        qwen_model = Qwen3ForCausalLM(qwen_config)
    else:
        qwen_config = Qwen3MoeConfig(
            **common_config,
            num_experts=lm_config.num_experts,
            num_experts_per_tok=lm_config.num_experts_per_tok,
            moe_intermediate_size=lm_config.moe_intermediate_size,
            norm_topk_prob=lm_config.norm_topk_prob,
        )
        qwen_model = Qwen3MoeForCausalLM(qwen_config)
        # ======= transformers-5.0的兼容低版本写法 =======
        if int(transformers.__version__.split(".")[0]) >= 5:
            # 删掉逐专家的键（路由器 mlp.gate 的键不含 'experts.'，保留），换成打包张量
            new_sd = {
                k: v
                for k, v in state_dict.items()
                if "experts." not in k or "gate.weight" in k
            }
            for l in range(lm_config.num_hidden_layers):
                p = f"model.layers.{l}.mlp.experts"
                new_sd[f"{p}.gate_up_proj"] = torch.cat(
                    [
                        torch.stack(
                            [
                                state_dict[f"{p}.{e}.gate_proj.weight"]
                                for e in range(lm_config.num_experts)
                            ]
                        ),
                        torch.stack(
                            [
                                state_dict[f"{p}.{e}.up_proj.weight"]
                                for e in range(lm_config.num_experts)
                            ]
                        ),
                    ],
                    dim=1,
                )
                new_sd[f"{p}.down_proj"] = torch.stack(
                    [
                        state_dict[f"{p}.{e}.down_proj.weight"]
                        for e in range(lm_config.num_experts)
                    ]
                )
            state_dict = new_sd

    qwen_model.load_state_dict(state_dict, strict=True)
    qwen_model = qwen_model.to(dtype)  # 转换模型权重精度
    qwen_model.save_pretrained(transformers_path)
    model_params = sum(p.numel() for p in qwen_model.parameters() if p.requires_grad)
    print(f"模型参数: {model_params / 1e6} 百万 = {model_params / 1e9} B (Billion)")
    tokenizer = AutoTokenizer.from_pretrained("../model/")
    tokenizer.save_pretrained(transformers_path)

    # ======= transformers-5.0的兼容低版本写法 =======
    if int(transformers.__version__.split(".")[0]) >= 5:
        tokenizer_config_path, config_path = os.path.join(
            transformers_path, "tokenizer_config.json"
        ), os.path.join(transformers_path, "config.json")
        json.dump(
            {
                **json.load(open(tokenizer_config_path, "r", encoding="utf-8")),
                "tokenizer_class": "PreTrainedTokenizerFast",
                "extra_special_tokens": {},
            },
            open(tokenizer_config_path, "w", encoding="utf-8"),
            indent=2,
            ensure_ascii=False,
        )
        config = json.load(open(config_path, "r", encoding="utf-8"))
        config["rope_theta"] = lm_config.rope_theta
        config["rope_scaling"] = None
        del config["rope_parameters"]
        json.dump(
            config,
            open(config_path, "w", encoding="utf-8"),
            indent=2,
            ensure_ascii=False,
        )
    print(f"模型已保存为 Transformers 格式: {transformers_path}")


def convert_transformers2torch(transformers_path: str, torch_path: str) -> None:
    """transformers 目录 → float16 的原生 state_dict。"""
    model = AutoModelForCausalLM.from_pretrained(
        transformers_path, trust_remote_code=True
    )
    torch.save({k: v.cpu().half() for k, v in model.state_dict().items()}, torch_path)
    print(f"模型已保存为 PyTorch 格式: {torch_path}")


def convert_merge_base_lora(
    base_torch_path: str, lora_path: str, merged_torch_path: str, lora_rank: int = 16
) -> None:
    """基座权重 + LoRA → 合并后的原生权重。依赖全局 lm_config。

    lora_rank 须与训练时一致；α 不用传，LoRA 文件里的 scaling 会在加载时恢复。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm_model = MiniMindForCausalLM(lm_config).to(device)
    state_dict = torch.load(base_torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    apply_lora(lm_model, rank=lora_rank)
    merge_lora(lm_model, lora_path, merged_torch_path)
    print(f"LoRA 已合并并保存为基模结构 PyTorch 格式: {merged_torch_path}")


def convert_jinja_to_json(jinja_path: str) -> None:
    """把模板文件打印成可粘贴进 tokenizer_config.json 的 "chat_template" 字段。"""
    with open(jinja_path, "r") as f:
        template = f.read()
    escaped = json.dumps(template)
    print(f'"chat_template": {escaped}')


def convert_json_to_jinja(json_file_path: str, output_path: str) -> None:
    """从 JSON 配置里取出 chat_template，写成 .jinja 文件。"""
    with open(json_file_path, "r") as f:
        config = json.load(f)
    template = config["chat_template"]
    with open(output_path, "w") as f:
        f.write(template)
    print(f"模板已保存为 jinja 文件: {output_path}")


if __name__ == "__main__":
    lm_config = MiniMindConfig(
        hidden_size=768, num_hidden_layers=8, max_seq_len=8192, use_moe=False
    )

    # convert torch to transformers
    torch_path = f"../out/full_sft_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    transformers_path = "../minimind-3"
    convert_torch2transformers(torch_path, transformers_path)

    # # merge lora
    # base_torch_path = f"../out/full_sft_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    # lora_path = f"../out/lora_identity_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    # merged_torch_path = f"../out/merge_identity_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth"
    # convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path)

    # convert_transformers2torch(transformers_path, torch_path)
    # convert_json_to_jinja('../model/tokenizer_config.json', '../model/chat_template.jinja')
    # convert_jinja_to_json('../model/chat_template.jinja')
