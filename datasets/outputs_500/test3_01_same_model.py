import json
import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
'''用prd method在同一模型上生成不同采样配置的推理过程，比较推理结果的差异。'''
# ==========================
# 1 模型路径
# ==========================
model_path = "/data/home/mengzy/meta-llama/Llama-3-8B-Instruct"

# ==========================
# 2 sampling configs
# ==========================
SAMPLING_CONFIGS = [
    {"temperature": 0.5, "top_p": 0.9},
    {"temperature": 0.2, "top_p": 0.9},
]

# ==========================
# 3 数据路径
# ==========================
input_file = "/data/home/mengzy/M3MAD-Bench/datasets/data/GSM8K.json"
output_file = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/test3_outputs_gsm8k.jsonl"

# ==========================
# 4 读取数据
# ==========================
with open(input_file, "r") as f:
    data = json.load(f)

# ==========================
# 5 构造 messages
# ==========================
def make_messages(query):

    messages = [
        {
            "role": "system",
            "content": "You are a careful mathematician who solves problems step by step." # math
            # "content": "You are a knowledgeable expert who answers multiple-choice questions by carefully reasoning step by step." #mmlu
        },
        {
            "role": "user",
            "content": f"{query}"
        }
    ]

    return messages

# ==========================
# 6 推理函数
# ==========================
def generate_reasoning(model, tokenizer, messages, sampling_config, max_new_tokens=2048):

    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():

        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=sampling_config["temperature"],
            top_p=sampling_config["top_p"],
            pad_token_id=tokenizer.eos_token_id
        )

    text = tokenizer.decode(
        outputs[0][input_ids.shape[-1]:],
        skip_special_tokens=True
    )

    return text.strip()

# ==========================
# 7 加载模型
# ==========================
print("Loading model...")

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True
)

tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="cuda:3"
)

# ==========================
# 8 推理 + 实时保存
# ==========================
with open(output_file, "w") as f_out:

    for i, sample in enumerate(data):

        query = sample.get("query") or sample.get("question")

        messages = make_messages(query)

        row = {
            "query": query
        }

        for idx, config in enumerate(SAMPLING_CONFIGS):

            reasoning = generate_reasoning(
                model,
                tokenizer,
                messages,
                config
            )

            row[f"config_{idx}_reasoning"] = reasoning

        # 保存
        f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
        f_out.flush()
        # exit(1)
        print(f"processed {i}")

print("Inference finished.")
print("Saved to:", output_file)