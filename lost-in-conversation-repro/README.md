# LLMs Get Lost in Multi-Turn Conversation — 本地复现

对论文 [LLMs Get Lost in Multi-Turn Conversation](https://arxiv.org/abs/2505.06120)（ICLR 2026 杰出论文）的**最小复现**：在 translation 翻译任务上，比较 FULL、CONCAT、SHARDED 三种交代方式的平均 BLEU。

## 复现结果

| 设置 | 平均 BLEU | 相对 FULL |
|---|---|---|
| FULL（一次性给全） | 0.2521 | 100% |
| CONCAT（拼接后一次给） | 0.1488 | 约 59% |
| SHARDED（逐轮分片给） | 0.0046 | 约 1.8% |

- 模型：Qwen2.5-0.5B-Instruct（本地 CPU 推理）
- 任务：translation（德译英），N=10，greedy 解码（temperature=0）
- 复现结论：SHARDED 相对 FULL 下降约 98%，多轮下降趋势成立；CONCAT 明显高于 SHARDED，说明拖累主要来自多轮交互本身，而非分片造成的信息丢失。

原始结果见 `results_translation.json`，运行日志见 `repro_run_05b.log`。

## 方案说明

- 复用官方评测框架（`simulator_full.py` / `simulator_sharded.py` 等）与官方评测逻辑（sacrebleu BLEU）。
- 仅将模型后端替换为本地模型：`model_openai.py` 提供与官方 `model_openai.py` 一致的 `generate` / `generate_json` 接口，底层用 transformers 加载本地模型。
- 复现脚本：`repro_translation.py`。

## 运行

```bash
pip install -r requirements.txt
# 准备本地模型（示例）
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir ./models/qwen2.5-0.5b-instruct

LOCAL_MODEL_DIR=./models/qwen2.5-0.5b-instruct \
LOCAL_MODEL_NAME=local-qwen2.5-0.5b \
N_SAMPLES=10 TEMPERATURE=0.0 \
OUT=results_translation.json \
python repro_translation.py
```

可选：`python plot_and_report.py` 绘制对比图并生成报告。

## 局限

- 用户模拟器由模型扮演而非真人；本次翻译任务不依赖用户模拟。
- 仅翻译任务、10 条指令、0.5B 小模型，绝对 BLEU 偏低，只用于验证趋势，不可与论文绝对值直接比较。
- 受限于沙箱 8GB 内存，使用更小的 0.5B 模型。

## 致谢与出处

- 论文：Philippe Laban, Hiroaki Hayashi, Yingbo Zhou, Jennifer Neville. *LLMs Get Lost in Multi-Turn Conversation*. ICLR 2026. arXiv:2505.06120.
- 官方仓库：https://github.com/microsoft/lost_in_conversation
