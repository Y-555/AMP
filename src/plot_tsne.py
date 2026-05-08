import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score # 新增导入客观聚类指标
import argparse
import os
from sklearn.preprocessing import normalize # 新增导入
import seaborn as sns # [新增] 用于绘制密度等高线
import umap # [新增] 导入 umap

def plot_tsne(data_path, output_img_name="tsne_prototypes.pdf"):
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return

    # 1. 加载数据
    data = np.load(data_path)
    embeddings = data['embeddings']  # [N, H]
    labels = data['labels']          # [N]
    prototypes = data['prototypes']  # [3, H]

    print(f"Loaded embeddings: {embeddings.shape}, Prototypes: {prototypes.shape}")

    # 2. 过滤掉标签为 -1 (Unknown) 的样本
    valid_idx = labels != -1
    embeddings = embeddings[valid_idx]
    labels = labels[valid_idx]

    # # === [新增这行核心代码] 归一化到单位球面上 ===
    # embeddings = normalize(embeddings, norm='l2') 
    # prototypes = normalize(prototypes, norm='l2')
    # # ==========================================
    # [新增核心操作] 计算实际高维球面空间的轮廓系数(Silhouette Score)
    # 基于余弦距离计算，客观反映 SSA 带来的聚类紧凑度提升
    try:
        sil_score = silhouette_score(embeddings, labels, metric='cosine')
        print(f"Cosine Silhouette Score: {sil_score:.4f}")
    except Exception as e:
        sil_score = 0.0
        print(f"Cannot calculate silhouette score: {e}")
    # ==========================================
    
    
    # 3. 拼接数据：样本 + 原型 (一起降维才能在同一个空间)
    # 假设原型顺序是 [POS, NEU, NEG] (根据你的初始化逻辑)
    # 为了画图方便，我们在 label 里给原型分配特殊 ID
    # 0: POS, 1: NEU, 2: NEG
    # 原型 ID 设为 10, 11, 12
    num_samples = embeddings.shape[0]
    num_protos = prototypes.shape[0]
    
    combined_data = np.vstack([embeddings, prototypes])
    
     # 4. [换用 UMAP 降维]
    print("Running UMAP instead of t-SNE...")
    # n_neighbors 越小，越关注局部微观紧凑度；min_dist 控制点挤在一起的程度
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)
    combined_2d = reducer.fit_transform(combined_data)
    
    
    samples_2d = combined_2d[:num_samples]
    protos_2d = combined_2d[num_samples:]

    # 5. 画图
    plt.figure(figsize=(10, 8))
    ax = plt.gca()  # [修复] 加上这一行，获取当前的坐标轴对象
    
    
    # 颜色映射
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c'] # 蓝、橙、绿
    sent_names = ['Positive', 'Neutral', 'Negative']

    # 画样本点与【密度轮廓】
    for i in range(3):
        idx = labels == i
        
        # 1. 绘制散点（将透明度降到极低，作为背景背景）
        ax.scatter(samples_2d[idx, 0], samples_2d[idx, 1], 
                    c=colors[i], label=sent_names[i], 
                    alpha=0.15, s=15, edgecolors='none')
        
        # 2. [新增] 绘制密度等高线（这是凸显 SSA 紧凑度的核心武器！）
        # 有 SSA 的图，这个圈会缩得很紧密；没 SSA 的图，圈会很弥散并互相交叠
        try:
            sns.kdeplot(
                x=samples_2d[idx, 0], y=samples_2d[idx, 1],
                color=colors[i], fill=True, alpha=0.3, thresh=0.15, levels=5, ax=ax
            )
        except Exception as e:
            pass # 忽略点太少导致无法 kde 的情况

    # 画原型点 (用大 X 表示)
    # 假设 prototypes[0]->POS, [1]->NEU, [2]->NEG (这取决于训练是否对齐，
    # 如果没显式对齐，可能顺序是乱的，需要人工核对一下图例，或者就把原型全画黑)
    
    # 这里我们假设它们是对齐的，或者用黑色醒目标记
    plt.scatter(protos_2d[:, 0], protos_2d[:, 1], 
                c='black', marker='X', s=300, linewidths=3, 
                label='Prototypes')

    # 添加文字标注 (P1, P2, P3)
    for i in range(num_protos):
        plt.text(protos_2d[i, 0]+0.5, protos_2d[i, 1]+0.5, f"P{i+1}", 
                 fontsize=14, fontweight='bold')

    # plt.title("Visualization of Sentiment Manifold & Prototypes", fontsize=16)
    # [修改为带量化指标的标题]
    plt.title(f"Sentiment Manifold & Prototypes\nCosine Silhouette Score: {sil_score:.4f}", fontsize=16)
    
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    
    # 保存
    save_path = os.path.dirname(data_path)
    img_path = os.path.join(save_path, output_img_name)
    plt.savefig(img_path, dpi=300)
    print(f"Plot saved to {img_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 你的 vis_data.npz 路径
    parser.add_argument("--data_path", type=str, required=True, help="Path to vis_data.npz")
    args = parser.parse_args()
    
    plot_tsne(args.data_path)