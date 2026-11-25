"""Visualisation des imputations/prévisions.
Owner : membre C.
"""
import matplotlib.pyplot as plt


def plot_imputation(samples, truth, cond_mask, idx=0, feature=0, title="Imputation"):
    """samples (n,B,L,D), truth (B,L,D), cond_mask (B,L,D).
    Trace vérité, médiane, intervalle 10-90% et points observés pour un exemple."""
    s = samples[:, idx, :, feature].cpu()
    y = truth[idx, :, feature].cpu()
    m = cond_mask[idx, :, feature].cpu().bool()
    L = y.shape[0]
    xs = range(L)

    median = s.median(dim=0).values
    q10 = s.quantile(0.1, dim=0)
    q90 = s.quantile(0.9, dim=0)

    plt.figure(figsize=(11, 4))
    plt.plot(xs, y, "k-", lw=2, label="Vérité")
    plt.plot(xs, median, "b--", lw=2, label="Médiane")
    plt.fill_between(xs, q10, q90, alpha=0.25, color="blue", label="Intervalle 10–90%")
    plt.scatter([i for i in xs if m[i]], y[m], c="green", s=40, zorder=5,
                label="Points observés")
    plt.legend(); plt.grid(alpha=0.3); plt.title(title)
    plt.tight_layout()
    return plt.gcf()
