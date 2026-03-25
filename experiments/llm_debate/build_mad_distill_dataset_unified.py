# 目录说明: mad_distill 用于真实 MAD debate 蒸馏实验, 包含重新运行多 agent debate 和从 debate_process 构造蒸馏集。
# 脚本作用: 通用版 MAD distillation 脚本, 通过 --task_type math|mcq 切换答案抽取逻辑, 适用于 GSM8K / MMLU / MedMCQA。
import argparse
import json
import math
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean

'''GSM8K:

python /data/home/mengzy/M3MAD-Bench/experiments/mad_distill/build_mad_distill_dataset_unified.py \
  --input_path /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/GSM8K_llm_debate.jsonl \
  --output_path /data/home/mengzy/M3MAD-Bench/experiments/mad_distill/gsm8k_div_mad_top2.jsonl \
  --report_path /data/home/mengzy/M3MAD-Bench/experiments/mad_distill/gsm8k_div_mad_report.json \
  --task_type math \
  --top_k 2
MMLU:

python /data/home/mengzy/M3MAD-Bench/experiments/mad_distill/build_mad_distill_dataset_unified.py \
  --input_path /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/mmlu_2k_div_mad.jsonl \
  --output_path /data/home/mengzy/M3MAD-Bench/experiments/mad_distill/mmlu_div_mad_top2.jsonl \
  --report_path /data/home/mengzy/M3MAD-Bench/experiments/mad_distill/mmlu_div_mad_report.json \
  --task_type mcq \
  --top_k 2
MedMCQA:

python /data/home/mengzy/M3MAD-Bench/experiments/mad_distill/build_mad_distill_dataset_unified.py \
  --input_path /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/MedMCQA_llm_debate.jsonl \
  --output_path /data/home/mengzy/M3MAD-Bench/experiments/mad_distill/medmcqa_top2.jsonl \
  --report_path /data/home/mengzy/M3MAD-Bench/experiments/mad_distill/medmcqa_report.json \
  --task_type mcq \
  --top_k 2'''
def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_text(x):
    if x is None:
        return None
    return str(x).strip().replace(",", "").replace("$", "")


def to_decimal(x):
    x = normalize_text(x)
    if x in (None, ""):
        return None
    try:
        return Decimal(x)
    except InvalidOperation:
        return None


def normalize_choice(text):
    if text is None:
        return None
    text = str(text).strip().upper()
    patterns = [
        r"\(([A-D])\)",
        r"\b([A-D])\)",
        r"\bOPTION\s*([A-D])\b",
        r"\bANSWER\s*(?:IS|:)?\s*\(?([A-D])\)?\b",
        r"\bFINAL ANSWER\s*(?:IS|:)?\s*\(?([A-D])\)?\b",
        r"^([A-D])$",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    return None


def extract_math_answer(text):
    if text is None:
        return None
    patterns = [
        r"####\s*([-+]?\d*\.?\d+)",
        r"\\boxed\{([^}]+)\}",
        r"(?:final answer|answer is|the answer is|therefore|thus|so)[^-\d]*([-+]?\d*\.?\d+)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if matches:
            return normalize_text(matches[-1])
    fallback = re.findall(r"[-+]?\d*\.?\d+", text.replace(",", ""))
    return normalize_text(fallback[-1]) if fallback else None


def extract_mcq_answer(text):
    return normalize_choice(text)


def extract_answer(text, task_type):
    if task_type == "math":
        return extract_math_answer(text)
    if task_type == "mcq":
        return extract_mcq_answer(text)
    raise ValueError(f"Unsupported task_type: {task_type}")


def is_correct(pred, gt, task_type):
    if task_type == "math":
        pred_num = to_decimal(pred)
        gt_num = to_decimal(gt)
        if pred_num is not None and gt_num is not None:
            return pred_num == gt_num
        return normalize_text(pred) == normalize_text(gt)
    if task_type == "mcq":
        return normalize_choice(pred) == normalize_choice(gt)
    raise ValueError(f"Unsupported task_type: {task_type}")


def tokenize(text):
    return re.findall(r"[a-z0-9\.]+", (text or "").lower())


def cosine_similarity(a, b):
    ca, cb = Counter(tokenize(a)), Counter(tokenize(b))
    if not ca or not cb:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in set(ca) & set(cb))
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def avg_pairwise_similarity(texts):
    if len(texts) < 2:
        return None
    sims = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            sims.append(cosine_similarity(texts[i], texts[j]))
    return mean(sims) if sims else None


def flatten_agent_context(agent_context):
    assistant_turns = []
    final_response = ""
    for msg in agent_context:
        if msg.get("role") == "assistant":
            content = msg.get("content", "")
            assistant_turns.append(content)
            final_response = content
    return "\n\n".join(assistant_turns).strip(), final_response


def extract_candidates(sample, task_type):
    candidates = []
    debate_process = sample.get("debate_process") or []
    gt = sample.get("gt")
    for agent_idx, agent_context in enumerate(debate_process):
        trajectory_text, final_response = flatten_agent_context(agent_context)
        pred = extract_answer(final_response, task_type)
        candidates.append(
            {
                "agent_idx": agent_idx,
                "trajectory_text": trajectory_text,
                "final_response": final_response,
                "pred_answer": pred,
                "correct": is_correct(pred, gt, task_type),
            }
        )
    return candidates


def greedy_diverse_selection(candidates, top_k):
    if not candidates:
        return []
    remaining = candidates[:]
    remaining.sort(key=lambda x: len(tokenize(x["trajectory_text"])), reverse=True)
    selected = [remaining.pop(0)]
    while remaining and len(selected) < top_k:
        best_idx = None
        best_score = None
        for idx, candidate in enumerate(remaining):
            max_sim = max(cosine_similarity(candidate["trajectory_text"], s["trajectory_text"]) for s in selected)
            score = (1.0 - max_sim, len(tokenize(candidate["trajectory_text"])))
            if best_score is None or score > best_score:
                best_score = score
                best_idx = idx
        selected.append(remaining.pop(best_idx))
    return selected


def build_sft_example(sample, candidate, rank, task_type):
    cot = candidate["trajectory_text"] or candidate["final_response"]
    return {
        "query": sample["query"],
        "gt": sample.get("gt"),
        "task_type": task_type,
        "selected_agent_idx": candidate["agent_idx"],
        "pred_answer": candidate["pred_answer"],
        "correct": candidate["correct"],
        "selection_rank": rank,
        "messages": [
            {"role": "user", "content": sample["query"]},
            {"role": "assistant", "content": cot},
        ],
        "response": cot,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--report_path", required=True)
    parser.add_argument("--task_type", required=True, choices=["math", "mcq"])
    parser.add_argument("--top_k", type=int, default=2)
    args = parser.parse_args()

    rows = load_jsonl(args.input_path)
    sft_rows = []
    selected_pairwise = []
    final_correct = 0
    queries_with_any_correct_agent = 0
    queries_with_at_least_topk_correct = 0
    correct_candidate_counts = []

    for sample in rows:
        final_pred = extract_answer(sample.get("response"), args.task_type)
        final_correct += int(is_correct(final_pred, sample.get("gt"), args.task_type))

        candidates = extract_candidates(sample, args.task_type)
        correct_candidates = [c for c in candidates if c["correct"]]
        correct_candidate_counts.append(len(correct_candidates))

        if correct_candidates:
            queries_with_any_correct_agent += 1
        if len(correct_candidates) >= args.top_k:
            queries_with_at_least_topk_correct += 1

        selected = greedy_diverse_selection(correct_candidates, args.top_k)
        selected_pairwise.append(avg_pairwise_similarity([c["trajectory_text"] for c in selected]))

        for rank, candidate in enumerate(selected, start=1):
            sft_rows.append(build_sft_example(sample, candidate, rank, args.task_type))

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_path, sft_rows)

    report = {
        "input_path": args.input_path,
        "output_path": args.output_path,
        "task_type": args.task_type,
        "num_queries": len(rows),
        "num_selected_examples": len(sft_rows),
        "top_k": args.top_k,
        "debate_final_accuracy": final_correct / len(rows) if rows else 0.0,
        "query_any_correct_agent_rate": queries_with_any_correct_agent / len(rows) if rows else 0.0,
        "query_at_least_topk_correct_rate": queries_with_at_least_topk_correct / len(rows) if rows else 0.0,
        "avg_correct_agent_cots_per_query": mean(correct_candidate_counts) if correct_candidate_counts else 0.0,
        "avg_selected_pairwise_similarity": mean([x for x in selected_pairwise if x is not None]) if any(x is not None for x in selected_pairwise) else None,
    }

    with open(args.report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
