import json
import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==========================
# 1 模型路径
# ==========================
model_paths = {
    "agent_a": "/data/home/mengzy/meta-llama/Llama-3-8B-Instruct",
    "agent_b": "/data/home/mengzy/meta-llama/Llama-3.2-3B-Instruct"
}

# ==========================
# 2 数据路径
# ==========================
input_file = "/data/home/mengzy/M3MAD-Bench/datasets/data/MATH_500.json"
output_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/math_reasoning_generate.jsonl"

# ==========================
# 3 读取数据
# ==========================
with open(input_file, "r") as f:
    data = json.load(f)

# ==========================
# 4 Prompt（专家 + 思考过程）
# ==========================
def make_prompt(query):

    prompt = f"""
You are an expert mathematician.

{query}

Please think step by step to solve the problem.

At the end give the final answer in the format:

Final Answer: <answer>
"""

    return prompt.strip()

# ==========================
# 5 推理函数
# ==========================
def generate_reasoning(model, tokenizer, prompt, max_new_tokens=512):

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6
        )

    text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    )

    return text.strip()

# ==========================
# 6 提取最终答案
# ==========================
def extract_final_answer(text):

    if text is None:
        return None

    match = re.search(r"Final Answer[:\s]*([^\n]+)", text, re.IGNORECASE)

    if match:
        return match.group(1).strip()

    # fallback：取最后一行
    lines = text.strip().split("\n")
    return lines[-1].strip()

# ==========================
# 7 加载模型
# ==========================
models = {}
tokenizers = {}

devices = {
    "agent_a": "cuda:6",
    "agent_b": "cuda:7"
}

for agent_name, model_path in model_paths.items():

    print(f"Loading {agent_name} ...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map=devices[agent_name]
    )

    models[agent_name] = model
    tokenizers[agent_name] = tokenizer

# ==========================
# 8 推理 + 每条实时保存
# ==========================
with open(output_file, "w") as f_out:

    for i, sample in enumerate(data):

        query = sample.get("query") or sample.get("question")

        prompt = make_prompt(query)

        row = {
            "query": query
        }

        for agent_name in model_paths.keys():

            reasoning = generate_reasoning(
                models[agent_name],
                tokenizers[agent_name],
                prompt
            )

            answer = extract_final_answer(reasoning)

            row[f"{agent_name}_reasoning"] = reasoning
            row[f"{agent_name}_answer"] = answer
        # 实时写入
        f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
        f_out.flush()
        exit(1)

        print(f"processed {i}")

print("Inference finished.")
print("Saved to:", output_file)