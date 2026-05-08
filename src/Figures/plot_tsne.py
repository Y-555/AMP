import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def plot_tsne_comparison(npz_path_base, npz_path_ours, save_path="tsne_comparison.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    titles = ["Baseline (w/o Prototype Clustering)", "Ours (w/ Prototype Clustering)"]
    file_paths = [npz_path_base, npz_path_ours]
    
    # 定义情感类别的颜色 (注意与论文图例保持一致)
    # 0: Pos (金), 1: Neu (蓝), 2: Neg (红), -1: 未知 (灰)
    colors = {0: '#F1C40F', 1: '#5DADE2', 2: '#EC7063', -1: '#BDC3C7'}
    labels_map = {0: 'Positive', 1: 'Neutral', 2: 'Negative', -1: 'Unknown'}

    for idx, path in enumerate(file_paths):
        ax = axes[idx]
        data = np.load(path)
        embs = data['embeddings']      # [N, 768]
        labels = data['labels']        # [N]
        protos = data.get('prototypes', np.array([])) # [3, 768] 或空
        
        # 将原型拼接到嵌入末尾以便在同一个空间降维
        if protos.size > 0:
            combined = np.vstack([embs, protos])
        else:
            combined = embs

        # 执行 t-SNE 降维
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        reduced = tsne.fit_transform(combined)
        
        reduced_embs = reduced[:len(embs)]
        reduced_protos = reduced[len(embs):] if protos.size > 0 else []

        # 绘制句子散点
        for class_id in [0, 1, 2, -1]:
            mask = (labels == class_id)
            if np.sum(mask) > 0:
                ax.scatter(reduced_embs[mask, 0], reduced_embs[mask, 1], 
                           c=colors[class_id], label=labels_map[class_id], 
                           alpha=0.6, s=15, edgecolors='none')
        
        # 绘制原型锚点 (使用黑色大五角星)
        if len(reduced_protos) > 0:
            ax.scatter(reduced_protos[:, 0], reduced_protos[:, 1], 
                       c='black', marker='*', s=300, edgecolor='white', linewidth=1.5, 
                       label='Learnable Prototypes', zorder=5)

        ax.set_title(titles[idx], fontsize=14, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if idx == 1:
            ax.legend(loc='lower right', frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to {save_path}")

if __name__ == '__main__':
    # 请替换为实际的模型输出路径
    path_base = "outputs/baseline_ckpt/vis_data.npz"
    path_ours = "outputs/ours_ckpt/vis_data.npz"
    
    plot_tsne_comparison(path_base, path_ours)