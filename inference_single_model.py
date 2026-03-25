import json
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# ==========================
# 1. 路径配置
# ==========================
model_path = "/data/home/mengzy/meta-llama/Llama-3-8B-Instruct"
data_path = "/data/home/mengzy/M3MAD-Bench/datasets/data/GSM-Hard_1k.json"
save_path = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/gsm_hard_1k_single_model.jsonl"

# ==========================
# 2. 加载数据
# ==========================
with open(data_path, "r") as f:
    data = json.load(f)

print(f"Loaded {len(data)} samples")

# ==========================
# 3. 初始化模型 & tokenizer
# ==========================
llm = LLM(
    model=model_path,
    tensor_parallel_size=1,
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True
)

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=2048
)

# ==========================
# 4. 构造 chat prompt（核心改动）
# ==========================
def build_prompt(query):
#     messages = [
#     {"role": "system", "content": "You are a knowledgeable assistant for multiple-choice questions."},
#     {"role": "user", "content": f"""Answer the following multiple-choice question.

# {query}

# Think step by step, then select the correct answer.

# Output format:
# #### <option>

# Rules:
# - The final answer must be one of A, B, C, or D
# - The last line MUST be in the format: #### <option>
# - Do not output anything after that line

# Final answer:"""}
# ]
    messages = [
        {"role": "system", "content": "You are a helpful math reasoning assistant."},
      {"role": "user", "content": f"""Solve the following math problem.

{query}

First think step by step.

Then output the final answer in EXACTLY this format:
#### <number>

Rules:
- The last line MUST be in the format: #### <number>
- Do not output anything after that line
- Do not add explanation after ####

Final answer:"""}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,              # ⚠️ vLLM 要 string
        add_generation_prompt=True   # ⚠️ 很关键
    )

    return prompt

# ==========================
# 5. 推理 + 实时写入
# ==========================
with open(save_path, "w") as fout:
    for item in tqdm(data):
        prompt = build_prompt(item["query"])

        output = llm.generate([prompt], sampling_params)[0]
        response = output.outputs[0].text.strip()

        result = {
            "query": item["query"],
            "gt": item["gt"],
            "response": response
        }

        fout.write(json.dumps(result, ensure_ascii=False) + "\n")
        fout.flush()

print(f"Saved to {save_path}")


# ''' gsm8k accuracy 评测脚本，提取 #### 后的答案进行比较'''
# import json
# import re
# from tqdm import tqdm

# INPUT_PATH = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/gsm8k_single_model.jsonl"
# OUTPUT_PATH = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/gsm8k_single_model_with_extract.jsonl"


# def extract_answer(text):
#     """
#     从 response 中提取 #### 后的答案
#     """
#     if text is None:
#         return None

#     # 匹配 #### 后面的数字（支持负数、小数）
#     match = re.findall(r"####\s*([-+]?\d*\.?\d+)", text)

#     if match:
#         return match[-1]  # 取最后一个（更稳）
#     return None


# def normalize(ans):
#     """
#     统一格式，方便比较
#     """
#     if ans is None:
#         return None
#     return str(ans).strip()


# correct = 0
# total = 0

# with open(INPUT_PATH, "r") as fin, open(OUTPUT_PATH, "w") as fout:
#     for line in tqdm(fin):
#         data = json.loads(line)

#         query = data.get("query")
#         gt = normalize(data.get("gt"))
#         response = data.get("response")

#         pred = extract_answer(response)
#         pred = normalize(pred)

#         is_correct = (pred == gt)

#         if pred is not None:
#             total += 1
#             if is_correct:
#                 correct += 1

#         new_item = {
#             "query": query,
#             "gt": gt,
#             "response": response,
#             "extract_answer": pred,
#             "correct": is_correct
#         }

#         fout.write(json.dumps(new_item, ensure_ascii=False) + "\n")


# acc = correct / total if total > 0 else 0

# print(f"Total: {total}")
# print(f"Correct: {correct}")
# print(f"Accuracy: {acc:.4f}")