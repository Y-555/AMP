import matplotlib.pyplot as plt
import numpy as np
import os

params = [0.01, 0.1, 0.2, 0.25, 0.3, 0.5]
x = np.arange(len(params))

# 数据
p_hli = [64.89, 65.10, 65.63, 66.20, 67.39, 65.42]
r_hli = [60.81, 61.37, 62.48, 61.55, 63.40, 61.18]
f1_hli = [62.79, 63.18, 64.02, 63.79, 65.33, 63.23]

p_ssa = [64.34, 67.20, 65.50, 66.40, 67.58, 65.42]
r_ssa = [61.37, 61.74, 62.11, 61.74, 63.59, 61.18]
f1_ssa = [64.34, 64.35, 63.76, 63.98, 65.52, 63.23]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

y_min, y_max = 60, 68

# ===== HLI =====
ax = axes[0]
ax.plot(x, p_hli, marker='o', markersize=5, linewidth=1.8, label='Precision')
ax.plot(x, r_hli, marker='s', markersize=5, linewidth=1.8, label='Recall')
ax.plot(x, f1_hli, marker='^', markersize=5, linewidth=1.8, label='F1')

ax.set_xticks(x)
ax.set_xticklabels(params)
ax.set_ylim(y_min, y_max)

ax.set_xlabel(r'(a) The value of $\alpha$ (HLI)')
ax.set_ylabel('Score (%)')

ax.grid(True, linestyle='--', alpha=0.5)

for spine in ax.spines.values():
    spine.set_linewidth(1.2)
ax.tick_params(direction='in')

# ax.set_title('HLI', fontsize=12)

ax.legend(loc='upper left',
          fontsize=8,
          frameon=True,
          framealpha=0.6)


# ===== SSA =====
ax = axes[1]
ax.plot(x, p_ssa, marker='o', markersize=5, linewidth=1.8, label='Precision')
ax.plot(x, r_ssa, marker='s', markersize=5, linewidth=1.8, label='Recall')
ax.plot(x, f1_ssa, marker='^', markersize=5, linewidth=1.8, label='F1')

ax.set_xticks(x)
ax.set_xticklabels(params)
ax.set_ylim(y_min, y_max)

ax.set_xlabel(r'(b)The value of $\beta$ (SSA)')
ax.set_ylabel('Score (%)')

ax.grid(True, linestyle='--', alpha=0.5)

for spine in ax.spines.values():
    spine.set_linewidth(1.2)
ax.tick_params(direction='in')

# ax.set_title('SSA', fontsize=12)

ax.legend(loc='upper left',
          fontsize=8,
          frameon=True,
          framealpha=0.6)


plt.tight_layout()

os.makedirs("Figures", exist_ok=True)
plt.savefig("Figures/param_analysis.pdf", bbox_inches='tight')

plt.show()