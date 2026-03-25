# 脚本作用: 通用版 compare 脚本, 对齐 div_mad 和 llm_debate 两个 jsonl, 从 response 中抽取答案并与 gt 比较, 适用于 GSM8K / MMLU / MedMCQA。
import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
'''GSM8K:
 "divmad_correct_accuracy": 0.116,
"debate_correct_accuracy": 0.215

python /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/compare_divmad_debate_unified.py \
  --divmad_path /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/GSM-Hard_1k_div_mad.jsonl \
  --debate_path /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/GSM-Hard_1k_llm_debate.jsonl \
  --output_path /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/GSM-Hard_1k_compare_result.jsonl \
  --task_type math
MMLU:
MedMCQA:
"divmad_correct_accuracy": 0.359,
"debate_correct_accuracy": 0.567
python /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/compare_divmad_debate_unified.py \
  --divmad_path /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/MedMCQA_1k_div_mad.jsonl \
  --debate_path /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/MedMCQA_1k_llm_debate.jsonl \
  --output_path /data/home/mengzy/M3MAD-Bench/datasets/outputs_500/MedMCQA_1k_compare_result.jsonl \
  --task_type mcq'''

def load_jsonl(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text(x):
    if x is None:
        return None
    return str(x).strip().replace(',', '').replace('$', '')


def to_decimal(x):
    x = normalize_text(x)
    if x in (None, ''):
        return None
    try:
        return Decimal(x)
    except InvalidOperation:
        return None


def extract_math_answer(text):
    if text is None:
        return None
    patterns = [
        r'####\s*([-+]?\d*\.?\d+)',
        r'\\boxed\{([^}]+)\}',
        r'(?:final answer|answer is|the answer is|therefore|thus|so)[^-\d]*([-+]?\d*\.?\d+)',
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if matches:
            return normalize_text(matches[-1])
    fallback = re.findall(r'[-+]?\d*\.?\d+', text.replace(',', ''))
    return normalize_text(fallback[-1]) if fallback else None


def extract_choice(text):
    if text is None:
        return None
    text = str(text).strip().upper()
    patterns = [
        r'\(([A-D])\)',
        r'\b([A-D])\)',
        r'\bOPTION\s*([A-D])\b',
        r'\bANSWER\s*(?:IS|:)?\s*\(?([A-D])\)?\b',
        r'\bFINAL ANSWER\s*(?:IS|:)?\s*\(?([A-D])\)?\b',
        r'^([A-D])$',
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    return None


def extract_answer(text, task_type):
    if task_type == 'math':
        return extract_math_answer(text)
    if task_type == 'mcq':
        return extract_choice(text)
    raise ValueError(f'Unsupported task_type: {task_type}')


def is_correct(pred, gt, task_type):
    if task_type == 'math':
        pred_num = to_decimal(pred)
        gt_num = to_decimal(gt)
        if pred_num is not None and gt_num is not None:
            return pred_num == gt_num
        return normalize_text(pred) == normalize_text(gt)
    if task_type == 'mcq':
        return extract_choice(pred) == extract_choice(gt)
    raise ValueError(f'Unsupported task_type: {task_type}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--divmad_path', required=True)
    parser.add_argument('--debate_path', required=True)
    parser.add_argument('--output_path', required=True)
    parser.add_argument('--task_type', required=True, choices=['math', 'mcq'])
    args = parser.parse_args()

    divmad_rows = load_jsonl(args.divmad_path)
    debate_rows = load_jsonl(args.debate_path)

    divmad_map = {row['query']: row for row in divmad_rows}
    debate_map = {row['query']: row for row in debate_rows}
    common_queries = [q for q in divmad_map if q in debate_map]

    results = []
    for query in common_queries:
        divmad_row = divmad_map[query]
        debate_row = debate_map[query]
        gt = divmad_row.get('gt', debate_row.get('gt'))
        divmad_answer = extract_answer(divmad_row.get('response'), args.task_type)
        debate_answer = extract_answer(debate_row.get('response'), args.task_type)
        results.append({
            'query': query,
            'gt': gt,
            'divmad_answer': divmad_answer,
            'debate_answer': debate_answer,
            'divmad_correct': is_correct(divmad_answer, gt, args.task_type),
            'debate_correct': is_correct(debate_answer, gt, args.task_type),
        })

    output_path = Path(args.output_path)
    with open(output_path, 'w', encoding='utf-8') as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    summary = {
        'task_type': args.task_type,
        'num_common_queries': len(results),
        'divmad_correct_accuracy': sum(int(row['divmad_correct']) for row in results)/len(results) if results else 0,
        'debate_correct_accuracy': sum(int(row['debate_correct']) for row in results)/len(results) if results else 0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
