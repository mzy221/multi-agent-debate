import json
import torch
import random
import numpy as np
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
''''测试指标是"reasoning_consistency"   "trajectory_kl_mean，用的是相同的model，保存了推理轨迹"'''
MODEL_NAME = "/data/home/mengzy/meta-llama/Llama-3-8B-Instruct"
DATA_PATH = "/data/home/mengzy/M3MAD-Bench/datasets/data/MMLU.json"

MAX_SAMPLES = 500
MAX_NEW_TOKENS = 128
TRAJ_K = 128
OUTPUT_FILE = "/data/home/mengzy/M3MAD-Bench/datasets/outputs/test1_outputs_96.jsonl"
SEED = 42

SAMPLING_CONFIGS = [
    {"temperature": 0.6, "top_p": 0.9},
    {"temperature": 0.2, "top_p": 0.9},
]

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def load_queries(path, max_samples=500):
    with open(path, "r") as f:
        data = json.load(f)

    samples = []

    # 从第96个开始，切片索引95，最多取max_samples个
    for item in data[95:95 + max_samples]:
        samples.append({
            "query": item["query"],
            "gt": item.get("gt", ""),
            "tag": item.get("tag", [])
        })

    return samples


def kl_divergence(p, q):

    p = p + 1e-8
    q = q + 1e-8

    return torch.sum(p * torch.log(p / q)).item()


def trajectory_kl(run_a, run_b, k=5):

    steps = min(k, len(run_a["probs"]), len(run_b["probs"]))

    kls = []

    for i in range(steps):

        p = run_a["probs"][i]
        q = run_b["probs"][i]

        kls.append(kl_divergence(p, q))

    return sum(kls) / len(kls)


embed_model = SentenceTransformer("all-MiniLM-L6-v2")
def reasoning_consistency(text_a, text_b):

    emb = embed_model.encode([text_a, text_b])

    emb_a = torch.tensor(emb[0])
    emb_b = torch.tensor(emb[1])

    sim = F.cosine_similarity(
        emb_a.unsqueeze(0),
        emb_b.unsqueeze(0)
    )

    return sim.item()


class Sampler:

    def __init__(self, model_name):

        print("Loading model...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )

        self.model.eval()

    def generate_with_probs(
        self,
        prompt,
        temperature,
        top_p,
        max_new_tokens=50
        ):

            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

            output = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True
            )

            generated_tokens = output.sequences[0]
            scores = output.scores

            probs = []
            token_ids = []

            prompt_len = inputs.input_ids.shape[1]

            for step, logits in enumerate(scores):

                prob = torch.softmax(logits[0], dim=-1)

                probs.append(prob.detach().cpu())

                token_id = generated_tokens[prompt_len + step].item()

                token_ids.append(token_id)

            generated_only = generated_tokens[prompt_len:]

            text = self.tokenizer.decode(generated_only, skip_special_tokens=True)

            return {
                "text": text,
                "token_ids": token_ids,
                "probs": probs
            }


############################################
# MAIN
############################################

def main():

    set_seed(SEED)

    queries = load_queries(DATA_PATH, MAX_SAMPLES)
    sampler = Sampler(MODEL_NAME)

    with open(OUTPUT_FILE, "w") as f:

        for idx, sample in enumerate(tqdm(queries)):

            instruction = "Think step by step to solve the question."
            prompt = instruction + "\n\n" + sample["query"] + "\nReasoning:\n"

            runs = []

            for cfg in SAMPLING_CONFIGS:
                set_seed(SEED)  
                output = sampler.generate_with_probs(
                    prompt=prompt,
                    temperature=cfg["temperature"],
                    top_p=cfg["top_p"],
                    max_new_tokens=MAX_NEW_TOKENS
                )

                runs.append(output)

            text_a = runs[0]["text"]
            text_b = runs[1]["text"]

            kl_traj = trajectory_kl(runs[0], runs[1], k=TRAJ_K)
            reason_sim = reasoning_consistency(text_a, text_b)

            result = {
                "query": sample["query"],
                "runs": [
                    {"text": text_a},
                    {"text": text_b}
                ],
                "metrics": {
                    "reasoning_consistency": reason_sim,
                    "trajectory_kl_mean": kl_traj
                }
            }

            f.write(json.dumps(result) + "\n")
            f.flush()
            # exit(1)

    print("Saved to", OUTPUT_FILE)

if __name__ == "__main__":

    main()