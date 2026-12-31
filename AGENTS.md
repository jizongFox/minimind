# AGENTS.md

MiniMind（`jingyaogong/minimind`）的 fork：用原生 PyTorch 实现并训练小型 LLM。没有测试套件和 CI，用下面的命令验证。

## 环境

- 使用主 checkout 根目录已有的 `.venv`，不要新建虚拟环境。worktree 里没有 `.venv`、`dataset/*.jsonl`、`out/`、`checkpoints/`，它们在主 checkout。
- `black`（88 列）和 `ruff` 不在 `.venv` 里，用 PATH 上的。现有代码并不干净：只检查改动的文件并对比前后，不要把整文件重排混进功能改动。
- `ruff` 的 `F722` 是 jaxtyping 形状字符串的误报。不要用 `--fix` 清理“未使用”的 import（见下面的导出约束）。

## 运行目录

默认路径相对当前目录，cwd 错了会找不到文件：

- `trainer/*.py`：在 `trainer/` 下运行。
- `scripts/*.py`：在 `scripts/` 下运行。`web_demo.py` 用 `streamlit run`，只扫描 `scripts/` 下的 transformers 格式模型目录。
- `eval_llm.py`：在仓库根目录运行。
- `scripts/convert_model.py` 没有命令行参数，要改 `__main__` 里的调用来选择转换方式。

## 验证

以下命令都从仓库根目录执行，主 checkout 和 worktree 通用。

训练冒烟测试（CPU，产物全部落在临时目录）：

```bash
PY="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv/bin/python"
root=$PWD; d=$(mktemp -d); mkdir $d/run; ln -s $root/model $d/model
for i in 1 2 3 4 5 6 7 8; do echo '{"text":"hello world"}'; done > $d/data.jsonl
(cd $d/run && HF_HOME=$d/hf HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 $PY $root/trainer/train_pretrain.py \
  --data_path $d/data.jsonl --device cpu --num_workers 0 --hidden_size 64 --num_hidden_layers 1 \
  --max_seq_len 32 --batch_size 2 --epochs 1 --log_interval 1)
```

导出后重新加载（改过 `model/` 就要跑）。`HF_HOME` 必须是新目录，否则缓存里的旧依赖文件会掩盖缺失：

```bash
PY="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv/bin/python"
d=$(mktemp -d); HF_HOME=$d/hf HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 D=$d $PY - <<'EOF'
import os, torch, transformers
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
MiniMindConfig.register_for_auto_class()
MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")
for moe in (False, True):
    out, ids = f"{os.environ['D']}/moe{moe:d}", torch.arange(3, 11)[None]
    m = MiniMindForCausalLM(MiniMindConfig(hidden_size=64, num_hidden_layers=1, use_moe=moe)).eval()
    m.save_pretrained(out)
    r = transformers.AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True).eval()
    assert torch.equal(m(ids).logits, r(ids).logits)
    print("ok", moe)
EOF
```

## 模型代码约束

- 导出的模型靠 `trust_remote_code` 加载：`model_minimind.py` 必须直接 import 它直接或间接依赖的每个本地文件，看起来没用到的也要保留。依赖文件平铺在 `model/` 下，不能放子包。
- `trainer_utils.init_model` 用 `strict=False`：改模块或参数名会让已有权重静默不加载。`state_dict` 键名还要能按 `strict=True` 载入 Qwen3 结构（`convert_model.py`）。
- `utils_model.py` 的模块不接收 config，只接收显式关键字参数。新超参数要沿 `MiniMindConfig` → `MiniMindModel` → `MiniMindBlock` → 子模块逐层传。
- `MiniMindForCausalLM.generate` 是自定义实现，不认识的参数（如 `max_length`）会被静默忽略。

## 训练

- 权重链：`pretrain`（默认从零）→ `full_sft` → LoRA / DPO / PPO / GRPO / Agent（默认从 `full_sft`）。
- 权重写到 `../out/`；续训文件固定写到 `../checkpoints/`，不受 `--save_dir` 影响。按默认参数运行会覆盖同名的已有文件。
- `checkpoints/` 没有被 git 忽略，不要 `git add -A`。
- PPO / GRPO / Agent 还需要仓库外的奖励模型（默认 `../../internlm2-1_8b-reward`）。
- `--use_wandb` 实际使用 SwanLab。

## 约定

- 注释、docstring、CLI help 用中文，commit 标题用英文。张量形状用 jaxtyping 标注。
- `NOTE(review):` 标记已知但未修的问题，改某个文件前先搜一下。
- PR 提到 fork：`gh pr create --repo jizongFox/minimind --base master`。除非明确要求，不要往上游 `jingyaogong/minimind` 提。
