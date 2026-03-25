# import json
# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer
# ''''测试指标是"answer 用的是不同的model"'''
# # ==========================
# # 1. 模型路径
# # ==========================
# model_paths = {
#     "agent_a": "/data/home/mengzy/meta-llama/Llama-3-8B-Instruct",
#     "agent_b": "/data/home/mengzy/meta-llama/Llama-3.2-3B-Instruct"
# }

# # ==========================
# # 2. 读取 MMLU 数据集
# # ==========================
# input_file = "/data/home/mengzy/M3MAD-Bench/datasets/data/MedMCQA.json"
# output_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs/MedMCQA_answer_only_generate.jsonl"

# with open(input_file, "r") as f:
#     data = json.load(f)

# # ==========================
# # 3. Prompt
# # ==========================
# def make_prompt(query):
#     return f"{query}\nPlease give the final answer only. Do not provide any explanation."

# # ==========================
# # 4. 生成答案
# # ==========================
# def generate_answer(model, tokenizer, prompt, max_new_tokens=10):
#     inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

#     with torch.no_grad():
#         output_ids = model.generate(
#             **inputs,
#             max_new_tokens=max_new_tokens,
#             do_sample=False
#         )

#     text = tokenizer.decode(
#         output_ids[0][inputs["input_ids"].shape[-1]:],
#         skip_special_tokens=True
#     )

#     return text.strip()

# # ==========================
# # 5. 加载模型
# # ==========================
# models = {}
# tokenizers = {}

# for agent_name, model_path in model_paths.items():

#     print(f"加载模型 {agent_name} ...")

#     tokenizer = AutoTokenizer.from_pretrained(
#         model_path,
#         trust_remote_code=True
#     )

#     tokenizer.pad_token = tokenizer.eos_token

#     model = AutoModelForCausalLM.from_pretrained(
#         model_path,
#         trust_remote_code=True,
#         torch_dtype=torch.float16,
#         device_map="cuda:7"
#     )

#     models[agent_name] = model
#     tokenizers[agent_name] = tokenizer

# # ==========================
# # 6. 推理 + 实时写入
# # ==========================
# with open(output_file, "w") as f_out:

#     for i, sample in enumerate(data):

#         query = sample.get("query") or sample.get("question")
#         prompt = make_prompt(query)

#         row = {"query": query}

#         for agent_name in model_paths.keys():

#             answer = generate_answer(
#                 models[agent_name],
#                 tokenizers[agent_name],
#                 prompt
#             )

#             row[f"{agent_name}_answer"] = answer

#         # 写入一行
#         f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
#         f_out.flush()

#         print(f"processed {i}")

# print("完成推理，结果已保存到:", output_file)




# import json
# import re

# input_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs/MedMCQA_answer_only_generate.jsonl"
# output_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs/MedMCQA_answer_clean.jsonl"

# def extract_choice(text):
#     if text is None:
#         return None
#     text = text.upper()
#     match = re.search(r'\b([ABCD])\b', text)
#     if match:
#         return match.group(1)
#     return None

# with open(input_file) as f_in, open(output_file, "w") as f_out:

#     for line in f_in:
#         row = json.loads(line)

#         row["agent_a_answer"] = extract_choice(row["agent_a_answer"])
#         row["agent_b_answer"] = extract_choice(row["agent_b_answer"])

#         f_out.write(json.dumps(row, ensure_ascii=False) + "\n")




import json

clean_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs/MedMCQA_answer_clean.jsonl"
compare_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs/MedMCQA_compare.jsonl"

# =========================
# 1 读取 clean 文件
# =========================
clean_dict = {}

with open(clean_file) as f:
    for line in f:
        row = json.loads(line)
        query = row["query"]

        clean_dict[query] = {
            "a": row["agent_a_answer"],
            "b": row["agent_b_answer"]
        }

# =========================
# 2 初始化统计
# =========================
stats = {
    "debate_only": 0,
    "divmad_only": 0,
    "both_correct": 0,
    "both_wrong": 0
}

# =========================
# 3 遍历 compare 文件
# =========================
with open(compare_file) as f:

    for line in f:
        row = json.loads(line)

        query = row["query"]
        debate = row["debate_correct"]
        divmad = row["divmad_correct"]

        if query not in clean_dict:
            continue

        a = clean_dict[query]["a"]
        b = clean_dict[query]["b"]

        same = (a == b)

        if not same:
            continue

        # 分类
        if debate and not divmad:
            stats["debate_only"] += 1

        elif divmad and not debate:
            stats["divmad_only"] += 1

        elif debate and divmad:
            stats["both_correct"] += 1

        else:
            stats["both_wrong"] += 1


# =========================
# 4 输出结果
# =========================
print("agent_a 和 agent_b 答案相同的样本数：")
print("只有 debate_correct 对:", stats["debate_only"])
print("只有 divmad_correct 对:", stats["divmad_only"])
print("两者都对:", stats["both_correct"])
print("两者都错:", stats["both_wrong"])