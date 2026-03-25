import json
import re

input_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/test3_outputs_gsm8k_summary.jsonl"
output_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/test3_outputs_gsm8k_steps.jsonl"

import re
import json

def extract_logical_steps(text):
    try:
        # 1️⃣ 提取 JSON 块
        match = re.search(r'//boxed\s*(\{.*\})', text, re.DOTALL)
        if not match:
            return []

        json_str = match.group(1)

        # 2️⃣ 修复非法反斜杠（关键！！）
        # 只保留合法 JSON 转义
        json_str = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', json_str)

        # 3️⃣ 去掉控制字符
        json_str = re.sub(r'[\x00-\x1f]', '', json_str)

        # 4️⃣ 解析
        data = json.loads(json_str)

        return data.get("logical_steps", [])

    except Exception as e:
        # 调试用（建议保留前几条看看）
        print("解析失败:", e)
        # print("problematic json:", json_str[:200])
        return []


with open(input_file, "r") as fin, open(output_file, "w") as fout:

    for idx, line in enumerate(fin):
        data = json.loads(line)

        summary0 = data.get("config_0_summary", "")
        summary1 = data.get("config_1_summary", "")

        steps0 = extract_logical_steps(summary0)
        steps1 = extract_logical_steps(summary1)

        result = {
            "query": data.get("query", ""),

            "config_0_summary": summary0,
            "config_0_logical_steps": steps0,

            "config_1_summary": summary1,
            "config_1_logical_steps": steps1
        }

        fout.write(json.dumps(result, ensure_ascii=False) + "\n")
        
        print(f"processed {idx}")

print("Done!")