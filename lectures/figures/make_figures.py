"""Draw the figures used in the lecture notes. All data are simulated.

    python make_figures.py            # all figures
    python make_figures.py scree xor  # only these

Needs numpy, scipy, and matplotlib. Each function below draws the PNG of the same name.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.stats import multivariate_normal

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA, INK, GRAY = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRAY, "xtick.color": "#666666", "ytick.color": "#666666",
    "lines.linewidth": 2, "legend.frameon": False, "figure.constrained_layout.use": True,
    "savefig.dpi": 150, "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(HERE / f"{name}.png")
    plt.close(fig)


# ---------- helpers ----------
def poly(x, p):
    return np.vander(x, p + 1, increasing=True)


def ridge_poly(x, y, p, lam):
    """Ridge fit of a polynomial; the intercept is not penalized."""
    X = poly(x, p)
    penalty = lam * np.eye(p + 1)
    penalty[0, 0] = 0
    return np.linalg.lstsq(X.T @ X + penalty, X.T @ y, rcond=None)[0]


def wave(x):
    return np.sin(np.pi * x)


def noisy_wave(seed=3, n=14, sd=0.3):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(-1, 1, n))
    return x, wave(x) + rng.normal(0, sd, n)


def cov_ellipse(ax, mean, cov, color, n_sd=2, **kw):
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse(mean, 2 * n_sd * np.sqrt(vals[1]), 2 * n_sd * np.sqrt(vals[0]),
                         angle=angle, fill=False, edgecolor=color, lw=2, **kw))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---------- Module 2 ----------
def poly_three_points():
    x, y = np.array([0.0, 1.0, 2.0]), np.array([0.6, 2.2, 2.6])
    xs = np.linspace(-0.4, 2.4, 200)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    axs[0].plot(xs, np.polyval(np.polyfit(x, y, 1), xs), color=BLUE)
    quad = np.polyval(np.polyfit(x, y, 2), xs)
    axs[1].plot(xs, quad, color=BLUE)
    bend = xs * (xs - 1) * (xs - 2)  # zero at all three points
    axs[2].plot(xs, quad + 1.6 * bend, color=BLUE)
    axs[2].plot(xs, quad - 1.6 * bend, color=ORANGE)
    for ax, t in zip(axs, ["Linear", "Quadratic", "Cubic (two of many)"]):
        ax.plot(x, y, "o", color=INK, ms=8, zorder=3)
        ax.set(title=t, xlabel="$x$", ylim=(-1.5, 5))
    axs[0].set_ylabel("$y$")
    save(fig, "poly_three_points")


def gradient_descent():
    J = lambda w: 0.5 * (w - 2) ** 2
    ws = np.linspace(-3.5, 7.5, 200)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, rate, w, n, off, t in [(axs[0], 0.35, -2.5, 9, (8, 6), r"Suitable learning rate"),
                              (axs[1], 2.15, 0.2, 7, (-42, -4), r"Learning rate too large")]:
        path = [w]
        for _ in range(n):
            path.append(path[-1] - rate * (path[-1] - 2))
        path = np.array(path)
        ax.plot(ws, J(ws), color=GRAY)
        ax.plot(path, J(path), "o-", color=BLUE, ms=7, lw=1.2)
        ax.annotate("start", (path[0], J(path[0])), xytext=off, textcoords="offset points")
        ax.set(title=t, xlabel="$w$")
    axs[0].set_ylabel("$J(w)$")
    save(fig, "gradient_descent")


def _fit_panels(name, settings):
    x, y = noisy_wave()
    xs = np.linspace(-1, 1, 300)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for i, (ax, (p, lam, t)) in enumerate(zip(axs, settings)):
        ax.plot(xs, wave(xs), "--", color=GRAY, lw=1.5, label="true curve")
        ax.plot(xs, poly(xs, p) @ ridge_poly(x, y, p, lam), color=BLUE, label="fit")
        ax.plot(x, y, "o", color=INK, ms=6, label="data")
        ax.set(title=t, xlabel="$x$", ylim=(-2.2, 2.2))
    axs[0].set_ylabel("$y$")
    axs[0].legend(fontsize=10, loc="upper left")
    save(fig, name)


def under_over_fit():
    _fit_panels("under_over_fit", [(1, 0, "$p = 1$: underfit"), (3, 0, "$p = 3$"), (10, 0, "$p = 10$: overfit")])


def ridge_lambda():
    _fit_panels("ridge_lambda", [(10, 0, r"$\lambda = 0$"), (10, 0.05, r"$\lambda = 0.05$"), (10, 100, r"$\lambda = 100$")])


def cross_validation():
    lams = np.logspace(-3.5, 2.5, 60)
    rng = np.random.default_rng(0)
    train, test = np.zeros(60), np.zeros(60)
    n_rep = 200
    for _ in range(n_rep):  # average over many simulated 80/20 splits for a smooth curve
        x = rng.uniform(-1, 1, 40)
        y = wave(x) + rng.normal(0, 0.4, 40)
        for k, lam in enumerate(lams):
            w = ridge_poly(x[:32], y[:32], 10, lam)
            e = (y - poly(x, 10) @ w) ** 2
            train[k] += e[:32].mean() / n_rep
            test[k] += e[32:].mean() / n_rep
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.semilogx(lams, train, color=BLUE)
    ax.semilogx(lams, test, color=ORANGE)
    b = test.argmin()
    ax.axvline(lams[b], color=GRAY, ls="--", lw=1)
    ax.plot(lams[b], test[b], "o", color=ORANGE, ms=8)
    ax.text(lams[b] * 1.2, 0.03, r"$\lambda^*$", fontsize=14)
    ax.text(lams[4], test[4] + 0.02, "test"), ax.text(lams[4], train[4] + 0.02, "train")
    ax.set(xlabel=r"$\lambda$", ylabel="mean squared error", ylim=(0, None))
    save(fig, "cross_validation")


def priors():
    w = np.linspace(-4, 4, 801)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(w, np.exp(-w**2 / 2) / np.sqrt(2 * np.pi), color=BLUE, label="Gaussian (ridge)")
    b = 1 / np.sqrt(2)  # variance 2 b^2 = 1
    ax.plot(w, np.exp(-abs(w) / b) / (2 * b), color=ORANGE, label="Laplace (LASSO)")
    ax.set(xlabel="$w_j$", ylabel="$P(w_j)$", ylim=(0, None))
    ax.legend()
    save(fig, "priors")


def ridge_lasso_paths():
    rng = np.random.default_rng(1)
    n, true = 80, np.array([3.0, -2.0, 1.2, 0, 0, 0])
    X = rng.normal(size=(n, 6)) + 0.6 * rng.normal(size=(n, 1))
    X = (X - X.mean(0)) / X.std(0)
    y = X @ true + rng.normal(0, 2.5, n)
    y = y - y.mean()

    def lasso(lam, w):
        for _ in range(500):  # coordinate descent
            for j in range(6):
                r = X[:, j] @ (y - X @ w + X[:, j] * w[j])
                w[j] = np.sign(r) * max(abs(r) - lam, 0) / (X[:, j] @ X[:, j])
        return w.copy()

    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    lr, ll = np.logspace(-1, 5, 80), np.linspace(0, 260, 80)
    R = np.array([np.linalg.solve(X.T @ X + l * np.eye(6), X.T @ y) for l in lr])
    w = np.linalg.solve(X.T @ X, X.T @ y)
    S = np.array([lasso(l, w) for l in ll])
    for j in range(6):
        c = BLUE if true[j] else GRAY
        axs[0].semilogx(lr, R[:, j], color=c)
        axs[1].plot(ll, S[:, j], color=c)
    axs[0].set(title="Ridge", xlabel=r"$\lambda$ (log scale)", ylabel="weight")
    axs[1].set(title="LASSO", xlabel=r"$\lambda$")
    for ax in axs:
        ax.axhline(0, color=INK, lw=0.6)
    zero_at = [ll[np.argmax(S[:, j] == 0)] if (S[:, j] == 0).any() else np.inf for j in range(6)]
    assert max(zero_at[3:]) < min(zero_at[:3]), zero_at  # the caption says unimportant ones go first
    save(fig, "ridge_lasso_paths")


def lq_balls():
    fig, axs = plt.subplots(1, 5, figsize=(11, 2.6), sharey=True)
    t = np.linspace(0, np.pi / 2, 4000)
    for ax, q in zip(axs, [4, 2, 1, 0.5, 0.1]):
        a, b = np.cos(t) ** (2 / q), np.sin(t) ** (2 / q)
        for sa, sb in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
            ax.plot(sa * a, sb * b, color=BLUE)
        ax.axhline(0, color=GRAY, lw=0.6, zorder=0), ax.axvline(0, color=GRAY, lw=0.6, zorder=0)
        ax.set(title=f"$q = {q}$", xlabel="$w_1$", aspect="equal", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
    axs[0].set_ylabel("$w_2$")
    save(fig, "lq_balls")


def binary_data():
    rng = np.random.default_rng(4)
    x = np.sort(rng.uniform(-30, 30, 60))
    y = (rng.random(60) < sigmoid(0.2 * x)).astype(float)
    X = np.c_[np.ones(60), x]
    lin = np.linalg.lstsq(X, y, rcond=None)[0]
    w = np.zeros(2)
    for _ in range(30):  # Newton's method
        p = sigmoid(X @ w)
        w += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
    xs = np.linspace(-40, 40, 200)
    XS = np.c_[np.ones(200), xs]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.axhspan(1, 1.5, color="#f0f0f0", lw=0), ax.axhspan(-0.5, 0, color="#f0f0f0", lw=0)
    ax.plot(xs + 90, XS @ lin, color=ORANGE, label="linear fit")
    ax.plot(xs + 90, sigmoid(XS @ w), color=BLUE, label="logistic fit")
    ax.plot(x + 90, y, "o", color=INK, ms=5, alpha=0.5, label="choices")
    ax.set(xlabel="stimulus angle (degrees)", ylabel="choice (0 = left, 1 = right)", ylim=(-0.4, 1.4), yticks=[0, 0.5, 1])
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(0, 0.93))
    save(fig, "binary_data")


def logistic():
    x = np.linspace(-6, 6, 300)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for w, c in [(0.5, AQUA), (1, BLUE), (4, ORANGE)]:
        ax.plot(x, sigmoid(w * x), color=c, label=f"$w = {w}$")
    ax.set(xlabel="$x$", ylabel="$f(x)$", yticks=[0, 0.5, 1])
    ax.legend()
    save(fig, "logistic")


# ---------- Module 3 ----------
def knn_boundaries():
    rng = np.random.default_rng(2)
    n = 80
    a = np.r_[rng.normal([-1, 1], 0.8, (n // 2, 2)), rng.normal([1.2, 0.6], 0.6, (n // 2, 2))]
    b = np.r_[rng.normal([0.2, -0.8], 0.8, (n // 2, 2)), rng.normal([2.4, 1.2], 0.6, (n // 2, 2))]
    X, y = np.r_[a, b], np.r_[np.zeros(n), np.ones(n)]
    g1, g2 = np.linspace(-3.2, 4.2, 220), np.linspace(-3, 3.2, 200)
    G = np.stack(np.meshgrid(g1, g2), -1).reshape(-1, 2)
    order = np.argsort(((G[:, None] - X[None]) ** 2).sum(-1), axis=1)
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.1), sharey=True)
    w = np.linalg.lstsq(np.c_[np.ones(2 * n), X], y, rcond=None)[0]
    maps = [("Linear", np.c_[np.ones(len(G)), G] @ w)]
    maps += [(f"$k = {k}$", y[order[:, :k]].mean(1)) for k in (1, 5, 25)]
    for ax, (t, z) in zip(axs, maps):
        ax.plot(*a.T, "o", color=BLUE, ms=4, alpha=0.8, label="class 1")
        ax.plot(*b.T, "s", color=ORANGE, ms=4, alpha=0.8, label="class 2")
        ax.contour(g1, g2, z.reshape(200, 220), [0.5], colors=INK, linewidths=1.5)
        ax.set(title=t, xlabel="$x_1$")
    axs[0].set_ylabel("$x_2$")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside right center", handletextpad=0.1)
    save(fig, "knn_boundaries")


# ---------- Module 4 ----------
def pca_ellipse():
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[3, 1.7], [1.7, 1.5]], 200)
    X -= X.mean(0)
    S = X.T @ X / 200
    vals, vecs = np.linalg.eigh(S)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.plot(*X.T, "o", color=GRAY, ms=4, alpha=0.5)
    cov_ellipse(ax, (0, 0), S, INK)
    for k, c, name, off in [(1, BLUE, "PC1", (8, 4)), (0, ORANGE, "PC2", (-38, -4))]:
        v = vecs[:, k] * np.sign(vecs[1, k]) * 2 * np.sqrt(vals[k])
        ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=3, shrinkA=0, shrinkB=0))
        ax.annotate(name, v, xytext=off, textcoords="offset points", weight="bold")
    ax.set(xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
    save(fig, "pca_ellipse")


def scree():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(300, 3)) * [3, 2.2, 1.6]
    W = np.linalg.qr(rng.normal(size=(10, 3)))[0]
    X = Z @ W.T + rng.normal(0, 0.6, (300, 10))
    vals = np.linalg.eigvalsh(np.cov(X.T))[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(range(1, 11), vals, color=[BLUE] * 3 + [GRAY] * 7, width=0.65)
    ax.annotate("elbow", (4, vals[3] + 0.1), (4.8, vals[1]), arrowprops=dict(arrowstyle="->", color=INK))
    ax.set(xlabel="principal component", ylabel=r"eigenvalue $\lambda_i$", xticks=range(1, 11))
    save(fig, "scree")


def pca_vs_lda():
    rng = np.random.default_rng(0)
    C = np.array([[4, 3.2], [3.2, 3.2]])
    a = rng.multivariate_normal([-0.8, 0.8], C, 150)
    b = rng.multivariate_normal([0.8, -0.8], C, 150)
    X = np.r_[a, b]
    pc = np.linalg.eigh(np.cov(X.T))[1][:, 1]
    Sw = np.cov(a.T) + np.cov(b.T)
    ld = np.linalg.solve(Sw, b.mean(0) - a.mean(0))
    ld /= np.linalg.norm(ld)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), width_ratios=[1.2, 1, 1])
    ax = axs[0]
    ax.plot(*a.T, "o", color=BLUE, ms=4, alpha=0.6, label="class 1")
    ax.plot(*b.T, "s", color=ORANGE, ms=4, alpha=0.6, label="class 2")
    m = X.mean(0)
    for v, name, off in [(pc * np.sign(pc[0]) * 5, "PC1", (4, 2)), (ld * 4, "LDA", (4, -10))]:
        ax.annotate("", m + v, m, arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.5, shrinkA=0, shrinkB=0))
        ax.annotate(name, m + v, xytext=off, textcoords="offset points", weight="bold")
    ax.set(xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
    ax.legend(fontsize=9, loc="upper left", handletextpad=0.1)
    for ax, v, t in [(axs[1], pc, "Projected onto PC1"), (axs[2], ld, "Projected onto LDA direction")]:
        bins = np.linspace((X @ v).min(), (X @ v).max(), 26)
        ax.hist(a @ v, bins, color=BLUE, alpha=0.6)
        ax.hist(b @ v, bins, color=ORANGE, alpha=0.6)
        ax.set(title=t, xlabel="projection", ylabel="count")
    save(fig, "pca_vs_lda")


def ridge_vs_pcr():
    d2 = np.array([40, 22, 12, 7, 4, 2, 1, 0.4])
    j = np.arange(1, 9)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(j, d2 / (d2 + 5), "o-", color=BLUE, ms=8, label=r"ridge: $d_j^2/(d_j^2+\lambda)$, $\lambda = 5$")
    ax.plot(j, (j <= 4).astype(float), "s-", color=ORANGE, ms=7, drawstyle="steps-mid", label="PCR: $M = 4$")
    ax.set(xlabel="component $j$ (decreasing $d_j^2$)", ylabel="factor applied", ylim=(-0.05, 1.3), yticks=[0, 0.5, 1])
    ax.legend(fontsize=10, loc="upper right")
    save(fig, "ridge_vs_pcr")


def em_gmm():
    rng = np.random.default_rng(5)
    X = np.r_[rng.multivariate_normal([-1.5, 0], [[1, 0.6], [0.6, 0.8]], 130),
              rng.multivariate_normal([2, 1], [[0.5, -0.2], [-0.2, 0.9]], 90)]
    mu, S, pi = np.array([[-0.5, 2.5], [0.5, -1.5]]), [np.eye(2)] * 2, np.array([0.5, 0.5])
    snaps, ll = {}, []
    for it in range(41):
        dens = np.stack([pi[k] * multivariate_normal(mu[k], S[k]).pdf(X) for k in (0, 1)], 1)
        ll.append(np.log(dens.sum(1)).sum())
        r = dens / dens.sum(1, keepdims=True)
        snaps[it] = (r, mu.copy(), list(S))
        Nk = r.sum(0)
        mu = (r.T @ X) / Nk[:, None]
        S = [((X - mu[k]).T * r[:, k]) @ (X - mu[k]) / Nk[k] for k in (0, 1)]
        pi = Nk / len(X)
    assert (np.diff(ll) >= -1e-9).all()
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 3.2))
    mix = matplotlib.colors.LinearSegmentedColormap.from_list("m", [BLUE, "#d0d0d0", ORANGE])
    for ax, it, t in zip(axs, (0, 5, 40), ("Start", "Iteration 5", "Converged")):
        r, m, s = snaps[it]
        ax.scatter(*X.T, c=r[:, 1], cmap=mix, vmin=0, vmax=1, s=12)
        for k, c in enumerate((BLUE, ORANGE)):
            cov_ellipse(ax, m[k], s[k], c)
        ax.set(title=t, xlabel="$x_1$", xlim=(-5, 5), ylim=(-4, 5))
    axs[0].set_ylabel("$x_2$")
    axs[3].plot(ll, color=INK)
    axs[3].set(title="Log-likelihood", xlabel="iteration")
    save(fig, "em_gmm")


# ---------- Module 5 ----------
def _two_classes(ax, zeros, ones):
    ax.plot(*np.array(zeros).T, "o", color=BLUE, ms=13, label="XOR = 0")
    ax.plot(*np.array(ones).T, "s", color=ORANGE, ms=12, label="XOR = 1")
    ax.set(xlim=(-0.4, 1.5), ylim=(-0.4, 1.5), xticks=[0, 1], yticks=[0, 1], aspect="equal")
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1, 1))


def xor():
    fig, ax = plt.subplots(figsize=(5, 3.4))
    _two_classes(ax, [(0, 0), (1, 1)], [(0, 1), (1, 0)])
    ax.set(xlabel="$x_1$", ylabel="$x_2$")
    save(fig, "xor")


def xor_hidden():
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    _two_classes(ax, [(0, 1), (1, 0)], [(1, 1)])  # (OR, NAND) of each input
    ax.plot([0.1, 1.5], [1.4, 0.0], "--", color=INK)
    for xy, s, off in [((0, 1), "(0,0)", (-14, -24)), ((1, 0), "(1,1)", (-14, -24)), ((1, 1), "(0,1) and (1,0)", (-30, 14))]:
        ax.annotate(s, xy, xytext=off, textcoords="offset points", fontsize=10)
    ax.set(xlabel="$z_1$ (OR)", ylabel="$z_2$ (NAND)")
    save(fig, "xor_hidden")


def sigmoid_bumps():
    x = np.linspace(0, 1, 600)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    up, down = sigmoid(60 * (x - 0.35)), sigmoid(60 * (x - 0.65))
    axs[0].plot(x, up, "--", color=BLUE, lw=1.5, label="step 1")
    axs[0].plot(x, down, "--", color=ORANGE, lw=1.5, label="step 2")
    axs[0].plot(x, up - down, color=INK, label="step 1 − step 2")
    axs[0].set(title="Two hidden units make a bump", xlabel="$x$", ylim=(-0.05, 1.45))
    axs[0].legend(fontsize=10, loc="upper left", ncols=3)
    f = lambda t: np.sin(2 * np.pi * t) + 0.5 * np.cos(5 * np.pi * t)
    e = np.linspace(0, 1, 13)
    e_out = e.copy(); e_out[0], e_out[-1] = -0.2, 1.2
    approx = sum(f((e[i] + e[i + 1]) / 2) * (sigmoid(250 * (x - e_out[i])) - sigmoid(250 * (x - e_out[i + 1]))) for i in range(12))
    axs[1].plot(x, f(x), color=GRAY, label="target function")
    axs[1].plot(x, approx, color=BLUE, label="sum of 12 bumps")
    axs[1].set(title="Many bumps approximate a function", xlabel="$x$", ylim=(-1.7, 2.1))
    axs[1].legend(fontsize=10, loc="upper right")
    save(fig, "sigmoid_bumps")


def activation_derivatives():
    x = np.linspace(-6, 6, 1201)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
    s = sigmoid(x)
    axs[0].plot(x, s, color=BLUE, label="sigmoid")
    axs[0].plot(x, np.maximum(x, 0), color=ORANGE, label="ReLU")
    axs[0].set(title="Activation $f(x)$", xlabel="$x$", ylim=(-0.1, 3))
    axs[1].plot(x, s * (1 - s), color=BLUE)
    axs[1].plot(x[x < 0], 0 * x[x < 0], color=ORANGE), axs[1].plot(x[x > 0], 0 * x[x > 0] + 1, color=ORANGE)
    axs[1].axhline(0.25, color=GRAY, ls=":", lw=1), axs[1].text(-6, 0.28, "1/4")
    axs[1].set(title="Derivative $f'(x)$", xlabel="$x$", ylim=(-0.05, 1.1))
    axs[0].legend(loc="upper left")
    save(fig, "activation_derivatives")


ALL = [poly_three_points, gradient_descent, under_over_fit, ridge_lambda, cross_validation, priors,
       ridge_lasso_paths, lq_balls, binary_data, logistic, knn_boundaries, pca_ellipse, scree,
       pca_vs_lda, ridge_vs_pcr, em_gmm, xor, xor_hidden, sigmoid_bumps, activation_derivatives]

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for f in ALL:
        if not wanted or f.__name__ in wanted:
            f()
            print("drew", f.__name__)
