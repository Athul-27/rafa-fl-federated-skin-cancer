import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.4,
    "figure.dpi": 150,
})

rounds = [0, 1, 2, 3, 4, 5]
accuracy = [0.5578, 0.5555, 0.7226, 0.7305, 0.7267, 0.7286]
loss = [1.2013, 1.2032, 0.6283, 0.6150, 0.6023, 0.6009]

BLUE = "#2563eb"
ORANGE = "#f97316"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

ax1.plot(rounds, accuracy, marker="o", color=BLUE, linewidth=2)
ax1.set_title("Global Accuracy vs Federated Rounds", fontsize=12, fontweight="bold")
ax1.set_xlabel("Federated Round")
ax1.set_ylabel("Global Test Accuracy")
ax1.set_xticks(rounds)
ax1.axvspan(-0.5, 1.5, color=ORANGE, alpha=0.08)
ax1.text(0.5, 0.56, "warm-up\n(all clients)", ha="center", fontsize=8, color=ORANGE)
for r, v in zip(rounds, accuracy):
    ax1.annotate(f"{v:.3f}", (r, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

ax2.plot(rounds, loss, marker="o", color=ORANGE, linewidth=2)
ax2.set_title("Global Loss vs Federated Rounds", fontsize=12, fontweight="bold")
ax2.set_xlabel("Federated Round")
ax2.set_ylabel("Global Loss")
ax2.set_xticks(rounds)
for r, v in zip(rounds, loss):
    ax2.annotate(f"{v:.3f}", (r, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

plt.tight_layout()
plt.savefig("assets/training_progress.png", bbox_inches="tight")
plt.close()

groups = ["Fitz I", "Fitz II", "Fitz III", "Fitz IV", "Fitz V"]
init = [0.5769, 0.6220, 0.5025, 0.5375, 0.5841]
final = [0.5769, 0.7881, 0.6657, 0.7892, 0.7103]

x = np.arange(len(groups))
w = 0.38

fig, ax = plt.subplots(figsize=(9, 4.8))
b1 = ax.bar(x - w / 2, init, w, label="Round 0 (initial global model)", color="#94a3b8")
b2 = ax.bar(x + w / 2, final, w, label="Round 5 (after RAFA-FL)", color=BLUE)
ax.set_title("Fairness Evaluation: Accuracy by Fitzpatrick Skin Type", fontsize=12, fontweight="bold")
ax.set_xlabel("Fitzpatrick Skin Type")
ax.set_ylabel("Test Accuracy")
ax.set_xticks(x)
ax.set_xticklabels(groups)
ax.set_ylim(0, 1.0)
ax.legend(loc="upper left", frameon=False)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8)

plt.tight_layout()
plt.savefig("assets/fairness_comparison.png", bbox_inches="tight")
plt.close()

print("charts written")