import json
import numpy as np
import matplotlib.pyplot as plt

jsonl_path = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/gsm8k_compare_result.jsonl"
rpd_path = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/rpd_results_gsm8k_same_model.npy"

rpd = np.load(rpd_path)

# ==========================
# 读取数据
# ==========================
debate_correct = []
divmad_correct = []

with open(jsonl_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        data = json.loads(line)

        if i >= len(rpd):
            break

        debate_correct.append(int(data.get("debate_correct", False)))
        divmad_correct.append(int(data.get("divmad_correct", False)))

rpd = rpd[:len(debate_correct)]

# ==========================
# 分桶（核心）
# ==========================
num_bins = 8
bins = np.linspace(min(rpd), max(rpd), num_bins + 1)

bin_centers = []
debate_acc = []
divmad_acc = []
counts = []

for i in range(num_bins):
    left = bins[i]
    right = bins[i+1]

    indices = [j for j in range(len(rpd)) if left <= rpd[j] < right]

    if len(indices) == 0:
        continue

    bin_centers.append((left + right) / 2)
    counts.append(len(indices))

    debate_acc.append(np.mean([debate_correct[j] for j in indices]))
    divmad_acc.append(np.mean([divmad_correct[j] for j in indices]))

# ==========================
# 画图
# ==========================
plt.figure(figsize=(8,6))

plt.plot(bin_centers, debate_acc, marker='o', label="Debate Accuracy")
plt.plot(bin_centers, divmad_acc, marker='s', label="DivMAD Accuracy")

plt.xlabel("RPD Distance")
plt.ylabel("Accuracy")
plt.title("Accuracy vs RPD (Bucketed Analysis)")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

save_path = "/data/home/mengzy/M3MAD-Bench/datasets/outputs_500/rpd_bucket_accuracy.png"
plt.savefig(save_path, dpi=300)
print("Saved to:", save_path)

plt.show()