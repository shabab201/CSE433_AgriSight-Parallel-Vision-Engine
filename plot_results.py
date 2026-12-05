import pandas as pd
import matplotlib.pyplot as plt

# ১. থ্রেড স্কেলিং এবং শিডিউলিং ডেটা লোড করা
df = pd.read_csv("benchmark_results.csv")
sched_df = pd.read_csv("scheduling_results.csv")

fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
fig.suptitle("Multi-Stage Parallel Crop Analytics Benchmark (C++ & OpenMP)", fontsize=15, fontweight="bold")


axes[0, 0].bar(df["Threads"].astype(str), df["ExecutionTime"], color=["#7f8c8d", "#3498db", "#2ecc71", "#e67e22"], width=0.5)
axes[0, 0].set_title("Execution Time vs. Thread Count (Lower is Better)", fontweight="bold")
axes[0, 0].set_xlabel("Number of Threads")
axes[0, 0].set_ylabel("Time (Seconds)")
axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)
for i, v in enumerate(df["ExecutionTime"]):
    axes[0, 0].text(i, v + (max(df["ExecutionTime"]) * 0.02), f"{v:.3f}s", ha="center", fontweight="bold")

# চার্ট ২: Speedup Curve
axes[0, 1].plot(df["Threads"], df["Speedup"], marker="o", linewidth=2.5, markersize=8, color="#2ecc71", label="Actual Speedup")
axes[0, 1].plot(df["Threads"], df["Threads"], linestyle="--", color="#95a5a6", label="Ideal Linear Speedup")
axes[0, 1].set_title("Speedup Scaling Curve", fontweight="bold")
axes[0, 1].set_xlabel("Number of Threads")
axes[0, 1].set_ylabel("Speedup (x)")
axes[0, 1].set_xticks(df["Threads"])
axes[0, 1].legend()
axes[0, 1].grid(True, linestyle="--", alpha=0.5)
for x, y in zip(df["Threads"], df["Speedup"]):
    axes[0, 1].text(x, y + 0.15, f"{y:.2f}x", ha="center", fontweight="bold")

# চার্ট ৩: Parallel Efficiency (%)
axes[1, 0].plot(df["Threads"], df["Efficiency"], marker="s", linewidth=2.5, markersize=8, color="#9b59b6")
axes[1, 0].set_title("Parallel Efficiency (%)", fontweight="bold")
axes[1, 0].set_xlabel("Number of Threads")
axes[1, 0].set_ylabel("Efficiency (%)")
axes[1, 0].set_ylim(0, 115)
axes[1, 0].set_xticks(df["Threads"])
axes[1, 0].grid(True, linestyle="--", alpha=0.5)
for x, y in zip(df["Threads"], df["Efficiency"]):
    axes[1, 0].text(x, y + 3, f"{y:.1f}%", ha="center", fontweight="bold")

# চার্ট ৪: OpenMP Scheduling Policy Comparison (Static vs Dynamic vs Guided)
colors_sched = ["#1abc9c", "#e74c3c", "#f39c12"]
axes[1, 1].bar(sched_df["Policy"], sched_df["Time"], color=colors_sched, width=0.45)
axes[1, 1].set_title("OpenMP Scheduling Policies on 8 Threads (Lower is Better)", fontweight="bold")
axes[1, 1].set_xlabel("Scheduling Clause")
axes[1, 1].set_ylabel("Execution Time (Seconds)")
axes[1, 1].grid(axis="y", linestyle="--", alpha=0.5)
for i, v in enumerate(sched_df["Time"]):
    axes[1, 1].text(i, v + (max(sched_df["Time"]) * 0.02), f"{v:.3f}s", ha="center", fontweight="bold")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("performance_charts.png", dpi=300)
print("Updated 'performance_charts.png' with 4 benchmark panels!")