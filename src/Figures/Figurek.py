import matplotlib.pyplot as plt
import numpy as np
import os

k = np.arange(1, 11)

lap14 = [64.76, 62.92, 62.54, 62.73, 61.44, 65.52, 65.52, 65.52, 65.52, 65.52]
res14 = [73.60, 73.87, 74.30, 73.42, 73.92, 76.37, 76.37, 76.37, 76.37, 76.37]
res15 = [65.99, 64.19, 66.47, 66.67, 67.08, 68.15, 68.15, 68.15, 68.15, 68.15]
res16 = [72.28, 72.37, 73.06, 72.31, 72.59, 75.43, 75.43, 75.43, 75.43, 75.43]


plt.figure(figsize=(8, 5))

plt.plot(k, lap14, marker='o', linewidth=2, label='14lap')
plt.plot(k, res14, marker='s', linewidth=2, label='14res')
plt.plot(k, res15, marker='^', linewidth=2, label='15res')
plt.plot(k, res16, marker='d', linewidth=2, label='16res')

plt.xlabel('The value of k', fontsize=12)
plt.ylabel('F1 Score (%)', fontsize=12)
plt.xticks(k)

plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)

# ✅ 保留完整边框
ax = plt.gca()
for spine in ['top', 'right', 'left', 'bottom']:
    ax.spines[spine].set_visible(True)
    ax.spines[spine].set_linewidth(1.2)  # 可选：让边框更清晰

plt.tight_layout()

# plt.savefig('k_analysis.pdf', format='pdf', bbox_inches='tight')
save_dir = "Figures"
os.makedirs(save_dir, exist_ok=True)

plt.savefig(os.path.join(save_dir, 'k_analysis.pdf'),
            format='pdf',
            bbox_inches='tight')

plt.show()