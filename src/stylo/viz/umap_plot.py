import matplotlib.pyplot as plt
import umap


def plot_umap(embeddings, labels, path="reports/figures/umap.png", seed=42):
    xy = umap.UMAP(n_components=2, metric="cosine", random_state=seed).fit_transform(embeddings)
    fig, ax = plt.subplots(figsize=(8, 6))
    for a in sorted(set(labels)):
        m = [l == a for l in labels]
        ax.scatter(xy[m, 0], xy[m, 1], s=8, label=a, alpha=0.7)
    ax.legend(markerscale=2); ax.set_title("UMAP эмбеддингов чанков по авторам")
    fig.savefig(path, dpi=150, bbox_inches="tight")
