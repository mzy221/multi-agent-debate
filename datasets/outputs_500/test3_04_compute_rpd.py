import json
import numpy as np
from tqdm import tqdm
from scipy.spatial.distance import cdist
from sentence_transformers import SentenceTransformer

# ==========================
# 1. 加载 embedding 模型
# ==========================
MODEL_PATH = "/data/home/mengzy/Qwen/Qwen3-Embedding-8B"

def load_embedding_model():
    print(f"--- Loading Embedding Model: {MODEL_PATH} ---")
    try:
        model = SentenceTransformer(MODEL_PATH, trust_remote_code=True)
        model.eval()
        return model
    except Exception as e:
        print(f"[Fatal Error] Failed to load embedding model: {e}")
        exit(1)

# ==========================
# 2. RPD 距离（完全复用你的）
# ==========================
def calculate_rpd_distance(summary_A, summary_B, embeddings_dict):
    
    steps_A = [
        s.get('step_description', '') 
        for s in summary_A.get('logical_steps', []) 
        if isinstance(s, dict) and s.get('step_description')
    ]
    steps_B = [
        s.get('step_description', '') 
        for s in summary_B.get('logical_steps', []) 
        if isinstance(s, dict) and s.get('step_description')
    ]

    if not steps_A or not steps_B:
        return 1.0 if steps_A or steps_B else 0.0

    try:
        embeds_A = np.array([embeddings_dict[s] for s in steps_A])
        embeds_B = np.array([embeddings_dict[s] for s in steps_B])
    except KeyError:
        return 1.0

    if len(embeds_A) <= len(embeds_B):
        shorter, longer = embeds_A, embeds_B
    else:
        shorter, longer = embeds_B, embeds_A

    cost_matrix = cdist(shorter, longer, metric='cosine')
    min_distances = np.min(cost_matrix, axis=1)

    return float(np.mean(min_distances))

# ==========================
# 3. 主函数：处理 jsonl
# ==========================
def compute_rpd_from_jsonl(input_path, output_path):
    print(f"--- Computing RPD distances ---")

    model = load_embedding_model()
    results = []

    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for idx, line in enumerate(tqdm(lines)):
        try:
            data = json.loads(line)

            steps_A = data.get("config_0_logical_steps", [])
            steps_B = data.get("config_1_logical_steps", [])

            if not steps_A or not steps_B:
                results.append(1.0)
                continue

            texts_to_embed = set()

            def extract_texts(steps):
                texts = []
                for s in steps:
                    if isinstance(s, dict):
                        desc = s.get("step_description")
                        if desc and isinstance(desc, str) and desc.strip():
                            texts.append(desc)
                            texts_to_embed.add(desc)
                return texts

            steps_A_text = extract_texts(steps_A)
            steps_B_text = extract_texts(steps_B)

            if not steps_A_text or not steps_B_text:
                results.append(1.0)
                continue

            # ===== embedding =====
            unique_texts = list(texts_to_embed)
            embeddings = model.encode(
                unique_texts,
                batch_size=32,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True   # ⭐ 推荐加上（更稳定 cosine）
            )
            embeddings_dict = dict(zip(unique_texts, embeddings))

            # ===== 构造 summary =====
            summary_A = {
                "logical_steps": [{"step_description": t} for t in steps_A_text]
            }
            summary_B = {
                "logical_steps": [{"step_description": t} for t in steps_B_text]
            }

            dist = calculate_rpd_distance(summary_A, summary_B, embeddings_dict)
            results.append(dist)

        except Exception as e:
            print(f"[Warning] line {idx} error: {e}")
            results.append(1.0)

    # ==========================
    # 4. 保存结果
    # ==========================
    results = np.array(results)
    np.save(output_path, results)

    print(f"\nSaved RPD results to: {output_path}")
    print(f"Mean RPD: {results.mean():.4f}")

# ==========================
# 5. 运行
# ==========================
if __name__ == "__main__":
    compute_rpd_from_jsonl(
        "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/test3_outputs_gsm8k_steps.jsonl",
        "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/rpd_results_gsm8k.npy"
    )