# 脚本作用: 重新读取 mmlu_2k_single_model_with_extract.jsonl, 从 response 中抽取选项答案, 与 gt 比较并保存新文件和准确率。
import json
import re
from pathlib import Path

INPUT_PATH = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/mmlu_2k_single_model_with_extract.jsonl"
OUTPUT_PATH = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/mmlu_2k_single_model_with_extract_recomputed.jsonl"
SUMMARY_PATH = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/mmlu_2k_single_model_accuracy_recomputed.json"


def extract_choice(text):
    if text is None:
        return None
    text = str(text).strip().upper()
    patterns = [
        r"####\s*([A-D])\b",
        r"\(([A-D])\)",
        r"\b([A-D])\)",
        r"\bANSWER\s*(?:IS|:)?\s*\(?([A-D])\)?\b",
        r"\bFINAL ANSWER\s*(?:IS|:)?\s*\(?([A-D])\)?\b",
        r"^([A-D])$",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    return None


def main():
    total = 0
    correct = 0
    output_rows = []

    with open(INPUT_PATH, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            gt = extract_choice(row.get("gt"))
            pred = extract_choice(row.get("response"))
            is_ok = (pred == gt) if pred is not None and gt is not None else False

            new_row = dict(row)
            new_row["extract_answer"] = pred
            new_row["correct"] = is_ok
            output_rows.append(new_row)

            total += 1
            correct += int(is_ok)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for row in output_rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "input_path": INPUT_PATH,
        "output_path": OUTPUT_PATH,
        "total": total,
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
