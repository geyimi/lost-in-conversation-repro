"""复现脚本：《LLMs Get Lost in Multi-Turn Conversation》translation 任务最小复现。

直接复用官方 simulator（simulator_full.py / simulator_sharded.py），
仅将模型后端替换为本地 Qwen2.5-1.5B-Instruct（见 model_openai.py）。

对比三种设置：
  full     —— 完整德文一次给出（单轮）
  concat   —— 分片内容一次性给出（多轮信息、单轮交互）
  sharded  —— 分片内容逐轮给出（多轮交互）
评测指标：sacrebleu 的 BLEU（与官方 evaluator 一致）。
"""

import os
import json
import time
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulator_full import ConversationSimulatorFull
from simulator_sharded import ConversationSimulatorSharded

random.seed(42)

N_SAMPLES = int(os.environ.get("N_SAMPLES", "10"))
MODEL_NAME = os.environ.get("LOCAL_MODEL_NAME", "local-qwen2.5-1.5b")
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))
DATASET = "data/sharded_translation.json"
OUT = os.environ.get("OUT", "results_translation.json")

print(f"[repro] temperature={TEMPERATURE}", flush=True)

with open(DATASET, "r", encoding="utf-8") as f:
    data = json.load(f)

samples = [d for d in data if d["task"] == "translation"][:N_SAMPLES]
print(f"[repro] 使用 {len(samples)} 条 translation 样本, 模型={MODEL_NAME}", flush=True)

results = []


def run_one(sample, conv_type):
    t0 = time.time()
    try:
        if conv_type in ("full", "concat"):
            sim = ConversationSimulatorFull(
                sample,
                assistant_model=MODEL_NAME,
                system_model=MODEL_NAME,
                run_concat=(conv_type == "concat"),
                temperature=TEMPERATURE,
                dataset_fn=DATASET,
                log_folder=None,
            )
        else:  # sharded
            sim = ConversationSimulatorSharded(
                sample,
                assistant_model=MODEL_NAME,
                system_model=MODEL_NAME,
                user_model=MODEL_NAME,
                assistant_temperature=TEMPERATURE,
                user_temperature=TEMPERATURE,
                dataset_fn=DATASET,
                log_folder=None,
            )
        ok, score = sim.run(save_log=False)
        n_turns = None
        if conv_type == "sharded":
            n_turns = sum(1 for m in sim.trace if m["role"] == "assistant")
        return {"ok": ok, "score": float(score) if score is not None else None,
                "n_turns": n_turns, "error": None,
                "seconds": round(time.time() - t0, 1)}
    except Exception as e:
        import traceback
        return {"ok": None, "score": None, "n_turns": None,
                "error": traceback.format_exc(),
                "seconds": round(time.time() - t0, 1)}


for i, sample in enumerate(samples):
    row = {"task_id": sample["task_id"], "n_shards": len(sample["shards"])}
    for conv_type in ("full", "concat", "sharded"):
        r = run_one(sample, conv_type)
        row[conv_type] = r
        print(f"[{i+1}/{len(samples)}] {sample['task_id']} {conv_type}: "
              f"score={r['score']} err={r['error'] is not None} ({r['seconds']}s)", flush=True)
    results.append(row)
    # 增量落盘 + 释放内存，中途失败也不丢已完成样本
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL_NAME, "temperature": TEMPERATURE,
                   "n_samples": len(results), "samples": results,
                   "partial": True}, f, ensure_ascii=False, indent=2)
    import gc
    gc.collect()

# 汇总
summary = {"model": MODEL_NAME, "temperature": TEMPERATURE,
           "n_samples": len(results), "samples": results}
for conv_type in ("full", "concat", "sharded"):
    scores = [r[conv_type]["score"] for r in results
              if r[conv_type].get("score") is not None]
    errors = [r for r in results if r[conv_type].get("error")]
    if scores:
        summary[f"{conv_type}_avg_bleu"] = round(sum(scores) / len(scores), 4)
        summary[f"{conv_type}_n_valid"] = len(scores)
    summary[f"{conv_type}_n_errors"] = len(errors)

sh_turns = [r["sharded"]["n_turns"] for r in results
            if r["sharded"].get("n_turns") is not None]
if sh_turns:
    summary["sharded_avg_turns"] = round(sum(sh_turns) / len(sh_turns), 2)

print("\n===== 汇总 =====")
for k, v in summary.items():
    if k != "samples":
        print(f"{k}: {v}")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"\n[repro] 结果已写入 {OUT}")
