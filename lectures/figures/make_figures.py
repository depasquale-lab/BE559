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
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle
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


def canvas(w, h, xlim, ylim, ncols=1):
    """Blank axes with equal scaling, for diagrams."""
    fig, axs = plt.subplots(1, ncols, figsize=(w, h))
    for ax in np.atleast_1d(axs):
        ax.set(xlim=xlim, ylim=ylim, aspect="equal")
        ax.axis("off")
    return fig, axs


def node(ax, x, y, label="", r=0.3, color=INK, fill="white", fs=13):
    ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=color, lw=1.8, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, zorder=4)


def arrow(ax, a, b, r=0.3, color=GRAY, lw=1.4, **kw):
    """Arrow between two nodes of radius r, stopping at their edges."""
    a, b = np.array(a, float), np.array(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    ax.annotate("", b - u * r, a + u * r, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


def layer(n, x, gap=0.9):
    return [(x, y) for y in gap * (np.arange(n)[::-1] - (n - 1) / 2)]


def connect(ax, left, right, r=0.3, **kw):
    for a in left:
        for b in right:
            arrow(ax, a, b, r=r, **{"lw": 0.9, **kw})


def grid(ax, x0, y0, values, fmt="{}", shade=None, color=INK, size=0.7, fs=12):
    """Matrix drawn as cells. (x0, y0) is the top left corner; shade is a boolean mask."""
    for i, row in enumerate(np.atleast_2d(values)):
        for j, v in enumerate(row):
            fc = "#cfe3fa" if shade is not None and shade[i][j] else "white"
            ax.add_patch(Rectangle((x0 + j * size, y0 - (i + 1) * size), size, size, facecolor=fc, edgecolor=color, lw=1))
            ax.text(x0 + (j + 0.5) * size, y0 - (i + 0.5) * size, fmt.format(v), ha="center", va="center", fontsize=fs)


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


def regression_network():
    fig, ax = canvas(5.2, 3.4, (-0.9, 5), (-2, 2))
    ins = [(0, 1.5), (0, 0.5), (0, -1.5)]
    for (x, y), t, w in zip(ins, ["$x_1$", "$x_2$", "$x_P$"], ["$w_1$", "$w_2$", "$w_P$"]):
        node(ax, x, y, t)
        arrow(ax, (x, y), (3, 0), r=0.33)
        ax.text(1.25, y * 0.58 + (0.17 if y > 0 else -0.42), w, color=BLUE, fontsize=13)
    ax.text(0, -0.5, r"$\vdots$", ha="center", va="center", fontsize=16)
    node(ax, 3, 0, r"$\Sigma$", color=BLUE)
    arrow(ax, (3, 0), (4.3, 0)), ax.text(4.15, 0, r"$\hat{y}$", va="center", fontsize=15)
    save(fig, "regression_network")


def gd_contours():
    A, best = np.array([[1.0, 0.45], [0.45, 0.7]]), np.array([1.0, 0.8])
    J = lambda w: 0.5 * np.einsum("...i,ij,...j", w - best, A, w - best)
    g = np.stack(np.meshgrid(np.linspace(-3, 4, 200), np.linspace(-3, 4, 200)), -1)
    path = [np.array([-2.3, 3.2])]
    for _ in range(25):
        path.append(path[-1] - 0.45 * A @ (path[-1] - best))
    path = np.array(path)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.contour(g[..., 0], g[..., 1], J(g), levels=[0.1, 0.4, 1, 2, 3.5, 5.5, 8], colors=GRAY, linewidths=1.2)
    ax.plot(*path.T, "o-", color=BLUE, ms=5, lw=1.2)
    ax.plot(*best, "*", color=ORANGE, ms=15, zorder=4)
    ax.annotate("start", path[0], xytext=(8, 4), textcoords="offset points")
    ax.annotate("minimum", best, xytext=(10, -14), textcoords="offset points")
    ax.set(xlabel="$w_1$", ylabel="$w_2$", aspect="equal")
    save(fig, "gd_contours")


def _penalty_panel(ax, best, lam, pen, w_star, title):
    ws = np.linspace(-2.2, 4.6, 601)
    loss, penalty = 0.5 * (ws - best) ** 2, lam * pen(ws)
    ax.plot(ws, loss, color=GRAY, label="loss")
    ax.plot(ws, penalty, "--", color=ORANGE, label="penalty")
    ax.plot(ws, loss + penalty, color=BLUE, label="loss + penalty")
    ax.plot(best, 0, "o", color=GRAY, ms=8, zorder=4)
    ax.plot(w_star, 0.5 * (w_star - best) ** 2 + lam * pen(w_star), "o", color=BLUE, ms=8, zorder=4)
    ax.set(title=title, xlabel="$w$", ylim=(-0.2, 6))


def ridge_penalty():
    """Top: the curves. Bottom: their slopes, which are equal and opposite at the minimum."""
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey="row", height_ratios=[1.2, 1])
    ws = np.linspace(-2.2, 4.6, 601)
    for (top, bottom), lam in zip(axs.T, [0.5, 2]):
        w_star = 3 / (1 + lam)
        _penalty_panel(top, 3, lam, lambda w: w ** 2 / 2, w_star, rf"$\lambda = {lam}$: minimum at $w = {w_star:.0f}$")
        top.set_xlabel("")
        bottom.plot(ws, 3 - ws, color=GRAY, label="toward data: $3 - w$")
        bottom.plot(ws, lam * ws, "--", color=ORANGE, label=r"toward zero: $\lambda w$")
        bottom.plot(w_star, lam * w_star, "o", color=BLUE, ms=8, zorder=4)
        bottom.axhline(0, color=GRAY, lw=0.8)
        bottom.set(xlabel="$w$", ylim=(-2, 6))
        guide = dict(color=BLUE, ls=":", lw=1.5, zorder=1)
        top.plot([w_star] * 2, [-0.2, 0.5 * (w_star - 3) ** 2 + lam * w_star ** 2 / 2], **guide)
        bottom.plot([w_star] * 2, [lam * w_star, 6], **guide)
    axs[0, 0].set_ylabel("curves")
    axs[1, 0].set_ylabel("pull on $w$ (slopes)")
    axs[0, 0].legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.55, 1))
    axs[1, 0].legend(fontsize=10, loc="upper right", handlelength=1.2, handletextpad=0.5,
                     borderaxespad=0, bbox_to_anchor=(1.02, 1))
    save(fig, "ridge_penalty")


def lasso_penalty():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    lam = 1.5
    _penalty_panel(axs[0], 1, lam, lambda w: w ** 2 / 2, 1 / (1 + lam), "Ridge: minimum near 0, at $w = 0.4$")
    _penalty_panel(axs[1], 1, lam, np.abs, max(1 - lam, 0), "LASSO: minimum exactly at $w = 0$")
    for ax in axs:
        ax.set(xlim=(-2, 3), ylim=(-0.2, 4.5))
    axs[0].legend(fontsize=10, loc="upper center")
    save(fig, "lasso_penalty")


def gaussian_noise():
    rng = np.random.default_rng(1)
    line = lambda x: 0.5 + 0.6 * x
    sd, x = 0.45, rng.uniform(0, 6, 60)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot([0, 6.6], [line(0), line(6.6)], color=BLUE)
    ax.plot(x, line(x) + rng.normal(0, sd, 60), "o", color=INK, ms=4, alpha=0.6)
    e = np.linspace(-3 * sd, 3 * sd, 100)
    for x0 in [1, 3, 5]:
        ax.plot([x0, x0], [line(x0) - 3 * sd, line(x0) + 3 * sd], color=ORANGE, lw=1)
        ax.fill_betweenx(line(x0) + e, x0, x0 + 0.75 * np.exp(-e ** 2 / (2 * sd ** 2)), color=ORANGE, alpha=0.35, lw=0)
        ax.plot(x0 + 0.75 * np.exp(-e ** 2 / (2 * sd ** 2)), line(x0) + e, color=ORANGE, lw=1.5)
    ax.text(6.65, line(6.6), r"$\hat{y}$", color=BLUE, va="center", fontsize=14)
    ax.annotate(r"$\mathcal{N}(\hat{y}_i, \sigma^2)$", (5.5, line(5) - 0.45), xytext=(5.3, 1.3), color=ORANGE, fontsize=13,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1))
    ax.set(xlabel="$x$", ylabel="$y$", xlim=(0, 7))
    save(fig, "gaussian_noise")


def concave():
    w = np.linspace(-3, 3, 600)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    g = lambda w: 4 - 0.5 * w ** 2
    bumps = lambda w: 3.2 * np.exp(-(w + 1.4) ** 2 / 0.7) + 4 * np.exp(-(w - 1.3) ** 2 / 0.9)
    axs[0].plot(w, g(w), color=BLUE)
    a, b = -2.2, 1.0
    axs[0].plot([a, b], [g(a), g(b)], "o--", color=ORANGE, ms=7, lw=1.5)
    axs[0].text(0, 0.9, "line between two points\nstays below the curve", color=ORANGE, fontsize=10, ha="center")
    axs[0].plot(0, 4, "*", color=INK, ms=14), axs[0].text(0, 4.25, "one maximum", ha="center")
    axs[1].plot(w, bumps(w), color=BLUE)
    for start, dx in [(-2.5, -1), (0.2, 1)]:  # gradient ascent from two starting points
        path = [start]
        for _ in range(60):
            path.append(path[-1] + 0.05 * (bumps(path[-1] + 1e-5) - bumps(path[-1] - 1e-5)) / 2e-5)
        path = np.array(path)
        axs[1].plot(path, bumps(path), "o-", color=ORANGE, ms=4, lw=1)
    axs[1].text(-1.4, 3.45, "stuck here", ha="center"), axs[1].text(1.3, 4.25, "best", ha="center")
    axs[0].set(title="Concave", ylim=(-0.6, 5)), axs[1].set(title="Not concave", ylim=(-0.6, 5))
    for ax in axs:
        ax.set(xlabel="$w$", yticks=[])
    axs[0].set_ylabel(r"$\log L(w)$")
    save(fig, "concave")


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
def model_grid():
    rng = np.random.default_rng(2)
    a, b = rng.normal([-1.2, -0.8], 0.45, (25, 2)), rng.normal([1.2, 0.8], 0.45, (25, 2))
    x = np.linspace(-2, 2, 30)
    y = 0.7 * x + rng.normal(0, 0.25, 30)
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.2))
    axs[0, 0].plot(*a.T, "o", color=BLUE, ms=5), axs[0, 0].plot(*b.T, "s", color=ORANGE, ms=5)
    axs[0, 0].plot([-1.6, 1.6], [2.2, -2.2], color=INK, lw=1.5)
    axs[0, 1].plot(*np.vstack([a, b]).T, "o", color=INK, ms=5)
    for m, c in [((-1.2, -0.8), BLUE), ((1.2, 0.8), ORANGE)]:
        cov_ellipse(axs[0, 1], m, 0.28 * np.eye(2), c, n_sd=2.2, ls="--")
    axs[1, 0].plot(x, y, "o", color=INK, ms=5), axs[1, 0].plot(x, 0.7 * x, color=BLUE)
    axs[1, 1].plot(x, y, "o", color=INK, ms=5)
    u = np.linalg.eigh(np.cov(x, y))[1][:, 1]
    u = u * np.sign(u[0])
    for v, n in [(u * 2.3, r"$\tilde{x}_1$"), (np.array([-u[1], u[0]]) * 1.3, r"$\tilde{x}_2$")]:
        axs[1, 1].annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5))
        axs[1, 1].text(*(v * 1.12), n, color=BLUE, fontsize=14, ha="center", va="center")
    for ax, t, yl in zip(axs.flat, ["Classification (Module 3)", "Clustering (Module 3)", "Regression (Module 2)", "Dimensionality reduction (Module 4)"],
                         ["$x_2$", "$x_2$", "$y$", "$x_2$"]):
        ax.set(title=t, xlabel="$x$" if yl == "$y$" else "$x_1$", ylabel=yl, xlim=(-2.9, 2.9), ylim=(-2.5, 2.5), xticks=[], yticks=[])
    fig.text(0.29, 1.01, "SUPERVISED", ha="center", weight="bold"), fig.text(0.77, 1.01, "UNSUPERVISED", ha="center", weight="bold")
    fig.text(-0.03, 0.75, "DISCRETE", rotation=90, va="center", weight="bold"), fig.text(-0.03, 0.26, "CONTINUOUS", rotation=90, va="center", weight="bold")
    fig.savefig(HERE / "model_grid.png", bbox_inches="tight")
    plt.close(fig)


def change_of_basis():
    rng = np.random.default_rng(4)
    X = rng.multivariate_normal([0, 0], [[2.2, 1.5], [1.5, 1.5]], 60)
    X -= X.mean(0)
    U = np.linalg.eigh(np.cov(X.T))[1][:, ::-1]
    U = U * np.sign(U[1])  # both PCs point up
    Y, p = X @ U, np.array([1.0, 2.6])
    q = p @ U
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.8))
    for ax, D, pt, names in [(axs[0], X, p, ("$x_1$", "$x_2$")), (axs[1], Y, q, ("PC1", "PC2"))]:
        ax.plot(*D.T, "o", color=GRAY, ms=4, alpha=0.6)
        ax.axhline(0, color=GRAY, lw=0.8), ax.axvline(0, color=GRAY, lw=0.8)
        ax.plot([pt[0], pt[0], 0], [0, pt[1], pt[1]], ":", color=ORANGE, lw=1.8)
        ax.plot(*pt, "o", color=ORANGE, ms=10, zorder=4)
        ax.annotate(f"({pt[0]:.1f}, {pt[1]:.1f})", pt, xytext=(9, -14 if pt[1] < 0 else 7), textcoords="offset points", color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1), zorder=5)
        ax.set(xlabel=names[0], ylabel=names[1], xlim=(-4.5, 4.5), ylim=(-4, 4), aspect="equal")
    for k, n in enumerate(["$u_1$", "$u_2$"]):
        axs[0].annotate("", U[:, k] * 2.6, (0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5))
        axs[0].text(*(U[:, k] * 3), n, color=BLUE, fontsize=14, ha="center", va="center")
        v = np.eye(2)[k] * 2.6
        axs[1].annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5))
        axs[1].text(*(np.eye(2)[k] * 3.1 + [0, 0.35 * (k == 0)]), n, color=BLUE, fontsize=14, ha="center", va="center")
    axs[0].set_title("Original coordinates, $x$"), axs[1].set_title("PC coordinates, $y = U^Tx$")
    save(fig, "change_of_basis")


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


def scatter_decomposition():
    rng = np.random.default_rng(7)
    centers = np.array([[-3, 0.8], [2.4, 2.8], [2.0, -2.2]])
    groups = [rng.normal(c, 0.6, (14, 2)) for c in centers]
    M = np.vstack(groups).mean(0)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for g, c, m in zip(groups, [GRAY, BLUE, GRAY], "o^s"):
        ax.plot(*g.T, m, color=c, ms=5, alpha=0.55)
        ax.plot(*g.mean(0), "X", color=INK, ms=10, zorder=4)
    Mk = groups[1].mean(0)
    xn = groups[1][np.argmax((groups[1] - Mk) @ [0.9, -0.5])]
    for a, b, c in [(M, xn, INK), (M, Mk, BLUE), (Mk, xn, ORANGE)]:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.3, shrinkA=0, shrinkB=2), zorder=5)
    ax.plot(*M, "*", color=INK, ms=16, zorder=6)
    ax.text(*(M + [-0.2, -0.45]), "$M$", fontsize=14, ha="right")
    ax.text(*(Mk + [-0.25, 0.25]), "$M_k$", fontsize=14, ha="right"), ax.text(*(xn + [0.18, -0.1]), "$x_n$", fontsize=14)
    ax.text(*((M + Mk) / 2 + [-0.2, 0.2]), "between", color=BLUE, ha="right"), ax.text(*((M + xn) / 2 + [0.25, -0.35]), "total")
    ax.annotate("within", (Mk + xn) / 2, xytext=(26, 26), textcoords="offset points", color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    ax.set(xlabel="$x_1$", ylabel="$x_2$", aspect="equal", xticks=[], yticks=[], xlim=(-5, 5))
    save(fig, "scatter_decomposition")


def pitcher_size():
    rng = np.random.default_rng(5)
    size = rng.normal(0, 1, 70)
    height, arm = 188 + 6 * size + rng.normal(0, 1.8, 70), 78 + 3.6 * size + rng.normal(0, 1.2, 70)
    so = 150 + 28 * size + rng.normal(0, 14, 70)
    Z = np.column_stack([(height - height.mean()) / height.std(), (arm - arm.mean()) / arm.std()])
    pc = Z @ np.ones(2) / np.sqrt(2)  # PC1 of two positively correlated z-scored variables
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.7))
    axs[0].plot(height, arm, "o", color=INK, ms=5, alpha=0.6)
    d = np.array([height.std(), arm.std()]) * 2.1
    c = np.array([height.mean(), arm.mean()])
    axs[0].annotate("", c + d, c - d, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5))
    axs[0].text(*(c + d * [0.45, 0.95]), "PC1: size", color=BLUE, ha="right")
    axs[1].plot(pc, so, "o", color=INK, ms=5, alpha=0.6)
    xs = np.array([pc.min(), pc.max()])
    axs[1].plot(xs, np.polyval(np.polyfit(pc, so, 1), xs), color=ORANGE)
    axs[0].set(title="Two correlated predictors", xlabel="height (cm)", ylabel="arm length (cm)")
    axs[1].set(title="Regress on PC1 instead", xlabel="PC1 score (size)", ylabel="strikeouts")
    save(fig, "pitcher_size")


def pls_matrices():
    fig, ax = canvas(9, 4.6, (-0.9, 11), (-3.5, 3))

    def block(x, y, w, h, name, rows, cols, stripes=None, color=INK):
        ax.add_patch(Rectangle((x, y - h), w, h, facecolor="white", edgecolor=color, lw=1.8))
        if stripes:  # shade the first component
            sw, sh = (w / 3, h) if stripes == "col" else (w, h / 3)
            ax.add_patch(Rectangle((x, y - sh), sw, sh, facecolor="#cfe3fa", edgecolor=color, lw=1))
        dx, dy = {"col": (w / 6, 0), "row": (0, -h / 6)}.get(stripes, (0, 0))  # keep the name off the shading
        ax.text(x + w / 2 + dx, y - h / 2 + dy, name, ha="center", va="center", fontsize=16)
        ax.text(x + w / 2, y + 0.12, cols, ha="center", va="bottom", color="#666666")
        ax.text(x - 0.12, y - h / 2, rows, ha="right", va="center", color="#666666")

    block(0, 2.4, 3, 2.3, "$X$", "$N$", "$D$")
    ax.text(3.7, 1.25, r"$\approx$", fontsize=20, ha="center", va="center")
    block(4.7, 2.4, 1.1, 2.3, "$Z$", "$N$", "$P$", "col", BLUE), block(6.7, 2.4, 3, 1.1, "$V^T$", "$P$", "$D$", "row", BLUE)
    block(1.3, -0.9, 0.4, 2.3, "$Y$", "$N$", "$1$")
    ax.text(3.7, -2.05, r"$\approx$", fontsize=20, ha="center", va="center")
    block(4.7, -0.9, 1.1, 2.3, "$Z$", "$N$", "$P$", "col", BLUE), block(6.7, -0.9, 0.4, 1.1, r"$\beta$", "$P$", "$1$", "row", BLUE)
    ax.text(8, -1.45, "The same scores $Z$\npredict both $X$ and $Y$", va="center")
    save(fig, "pls_matrices")


def ridge_vs_pcr():
    d2 = np.array([40, 22, 12, 7, 4, 2, 1, 0.4])
    j = np.arange(1, 9)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(j, d2 / (d2 + 5), "o-", color=BLUE, ms=8, label=r"ridge: $d_j^2/(d_j^2+\lambda)$, $\lambda = 5$")
    ax.plot(j, (j <= 4).astype(float), "s-", color=ORANGE, ms=7, drawstyle="steps-mid", label="PCR: $M = 4$")
    ax.set(xlabel="component $j$ (decreasing $d_j^2$)", ylabel="factor applied", ylim=(-0.05, 1.3), yticks=[0, 0.5, 1])
    ax.legend(fontsize=10, loc="upper right")
    save(fig, "ridge_vs_pcr")


def ppca_generative():
    rng = np.random.default_rng(3)
    mu, w, sd, z = np.array([2.2, 1.8]), np.array([1.1, 0.75]), 0.32, 1.1
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    zs = np.linspace(-3.2, 3.2, 200)
    pdf = lambda t: np.exp(-t ** 2 / 2) / np.sqrt(2 * np.pi)
    axs[0].plot(zs, pdf(zs), color=BLUE), axs[0].fill_between(zs, pdf(zs), color=BLUE, alpha=0.12)
    axs[0].plot([z, z], [0, pdf(z)], color=ORANGE, lw=1.5), axs[0].plot(z, 0, "o", color=ORANGE, ms=9, clip_on=False, zorder=4)
    axs[0].set(title="1. Draw $z$ from $p(z)$", xlabel="$z$", ylim=(0, 0.45), yticks=[])
    line = mu + np.outer([-2.1, 2.1], w)
    for ax in axs[1:]:
        ax.plot(*line.T, color=GRAY, lw=1.5)
        ax.set(xlabel="$x_1$", ylabel="$x_2$", xlim=(-1, 5.4), ylim=(-0.7, 4.3), aspect="equal", xticks=[], yticks=[])
    m = mu + w * z
    for k in [1, 2]:
        axs[1].add_patch(Circle(m, k * sd, fill=False, edgecolor=ORANGE, lw=1.5))
    axs[1].plot(*m, "o", color=ORANGE, ms=8), axs[1].plot(*mu, "o", color=INK, ms=7)
    axs[1].text(*(mu + [0.12, -0.42]), r"$\mu$", fontsize=14), axs[1].text(*(m + [-0.35, 0.72]), r"$Wz + \mu$", fontsize=13, ha="right", va="center")
    axs[1].set_title(r"2. Map to $Wz + \mu$, add noise")
    C = np.outer(w, w) + sd ** 2 * np.eye(2)
    X = mu + rng.normal(size=(250, 1)) * w + rng.normal(0, sd, (250, 2))
    axs[2].plot(*X.T, "o", color=INK, ms=3, alpha=0.3)
    for k in [1, 2]:
        cov_ellipse(axs[2], mu, C, BLUE, n_sd=k)
    axs[2].set_title("3. Repeat: $p(x)$ is Gaussian")
    save(fig, "ppca_generative")


def latent_graphs():
    fig, axs = canvas(10.5, 2.7, (-1.1, 6.7), (-0.6, 2.4), ncols=2)
    for ax, chain, t in [(axs[0], False, "GMM, PPCA, factor analysis: independent $z_n$"), (axs[1], True, "HMM, linear dynamical system: a chain")]:
        xs = [0, 1.7, 3.4, 5.6]
        for x, n in zip(xs, ["1", "2", "3", "N"]):
            node(ax, x, 1.6, f"$z_{n}$", r=0.37, color=BLUE), node(ax, x, 0, f"$x_{n}$", r=0.37, fill="#e8e8e8")
            arrow(ax, (x, 1.6), (x, 0), r=0.37, color=INK)
        ax.text(4.5, 0, r"$\cdots$", ha="center", va="center", fontsize=16), ax.text(4.5, 1.6, r"$\cdots$", ha="center", va="center", fontsize=16)
        if chain:
            arrow(ax, (0, 1.6), (1.7, 1.6), r=0.37, color=ORANGE, lw=2), arrow(ax, (1.7, 1.6), (3.4, 1.6), r=0.37, color=ORANGE, lw=2)
            ax.annotate("", (4.2, 1.6), (3.77, 1.6), arrowprops=dict(arrowstyle="-", color=ORANGE, lw=2, shrinkA=0, shrinkB=0))
            ax.annotate("", (5.23, 1.6), (4.8, 1.6), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2, shrinkA=0, shrinkB=0))
        ax.set_title(t)
    save(fig, "latent_graphs")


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
def perceptron():
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.7), width_ratios=[1.35, 1])
    ax = axs[0]
    ax.set(xlim=(-0.5, 7), ylim=(-1.9, 2.1), aspect="equal"), ax.axis("off")
    for y, n in [(1.2, "1"), (-1.2, "2")]:
        node(ax, 0, y, f"$x_{n}$", r=0.37), arrow(ax, (0, y), (2.5, 0), r=0.42)
        ax.text(1.35, y * 0.62 + (0.12 if y > 0 else -0.5), f"$w_{n}$", color=BLUE, fontsize=14)
    node(ax, 2.5, 0, r"$\Sigma$", r=0.42, color=BLUE, fs=15)
    arrow(ax, (2.5, 0), (4.5, 0), r=0.42), ax.text(3.45, 0.2, "$w^Tx$", ha="center", fontsize=12)
    node(ax, 4.5, 0, "", r=0.42, color=ORANGE)
    ax.plot([4.25, 4.5, 4.5, 4.75], [-0.18, -0.18, 0.18, 0.18], color=ORANGE, lw=2.2, zorder=5)
    arrow(ax, (4.5, 0), (6.2, 0), r=0.42), ax.text(5.95, 0, r"$\hat{y}$", va="center", fontsize=16)
    ax.text(2.5, -0.85, "1. sum the\ninputs", ha="center", va="center", fontsize=10), ax.text(4.5, -0.85, "2. apply the\nnonlinearity", ha="center", va="center", fontsize=10)
    rng = np.random.default_rng(6)
    a, b = rng.normal([1.1, 1.1], 0.4, (18, 2)), rng.normal([2.9, 2.9], 0.4, (18, 2))
    axs[1].plot(*a.T, "o", color=BLUE, label=r"$y = -1$"), axs[1].plot(*b.T, "s", color=ORANGE, label=r"$y = +1$")
    axs[1].plot([0, 2.9], [4, 1.1], "--", color=INK, lw=1.5)
    axs[1].annotate("", (2.65, 2.65), (2, 2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
    axs[1].text(2.12, 2.5, "$w$", fontsize=14)
    axs[1].set(xlabel="$x_1$", ylabel="$x_2$", xlim=(0, 4.2), ylim=(0, 4.2), xticks=[], yticks=[], aspect="equal")
    axs[1].legend(loc="lower right", fontsize=10, handletextpad=0.2, frameon=True, edgecolor="white")
    save(fig, "perceptron")


def computational_graph():
    x, y, z = 1.0, np.pi / 2, 1.0
    a, b = 2 * x, np.sin(y)
    c = a / b
    d = c * z
    e = np.log(1 + d)
    f = np.tanh(e)
    local = [2, 1 / b, z, 1 / (1 + d), 1 - f ** 2]  # da/dx, dc/da, dd/dc, de/dd, df/de
    fig, ax = canvas(11, 3.9, (-0.9, 12.4), (-2.2, 2.3))
    chain = [(0, "$x$", x), (2.2, "$a = 2x$", a), (4.4, "$c = a/b$", c), (6.6, "$d = cz$", d), (8.8, "$e = \\ln(1+d)$", e), (11.2, "$f = \\tanh(e)$", f)]

    def box(px, py, t, v, color=INK, w=1.7):
        ax.add_patch(FancyBboxPatch((px - w / 2, py - 0.36), w, 0.72, boxstyle="round,pad=0.02,rounding_size=0.2", facecolor="white", edgecolor=color, lw=1.7, zorder=3))
        ax.text(px, py + 0.09, t, ha="center", va="center", fontsize=11, zorder=4)
        ax.text(px, py - 0.2, f"{v:.2f}".rstrip("0").rstrip("."), ha="center", va="center", fontsize=9.5, color=BLUE, zorder=4)

    widths = [0.9, 1.4, 1.4, 1.4, 1.75, 1.75]
    for (px, t, v), w in zip(chain, widths):
        box(px, 0, t, v, w=w)
    names = [r"\partial a}{\partial x", r"\partial c}{\partial a", r"\partial d}{\partial c", r"\partial e}{\partial d", r"\partial f}{\partial e"]
    for k in range(5):
        l, r = chain[k][0] + widths[k] / 2, chain[k + 1][0] - widths[k + 1] / 2
        ax.annotate("", (r, 0.12), (l, 0.12), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, shrinkA=0, shrinkB=0))
        ax.annotate("", (l, -0.62), (r, -0.62), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.6, shrinkA=0, shrinkB=0))
        ax.text((l + r) / 2, -1.12, r"$\frac{%s}$" % names[k] + f" = {local[k]:.2f}".rstrip("0").rstrip("."), ha="center", va="center", fontsize=12, color="#b34a12")
    box(4.4, 1.65, "$b = \\sin y$", b, w=1.4), box(2.2, 1.65, "$y$", y, w=0.9), box(6.6, 1.65, "$z$", z, w=0.9)
    for p, q in [((2.65, 1.65), (3.7, 1.65)), ((4.4, 1.29), (4.4, 0.38)), ((6.6, 1.29), (6.6, 0.38))]:
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, shrinkA=0, shrinkB=0))
    ax.text(9.9, 1.6, "forward: values", color=BLUE, ha="center"), ax.text(9.9, 1.15, "backward: local derivatives", color="#b34a12", ha="center")
    ax.text(5.6, -1.9, r"$\frac{\partial f}{\partial x} = $ " + r" $\times$ ".join(f"{v:.2f}".rstrip("0").rstrip(".") for v in local[::-1]) + f" = {np.prod(local):.2f}", ha="center", va="center", fontsize=13)
    save(fig, "computational_graph")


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


def mlp():
    fig, ax = canvas(7.4, 4, (-0.7, 8.2), (-2.3, 2.5))
    L = [layer(3, 0), layer(4, 2.3), layer(4, 4.6), layer(1, 6.9)]
    for l, r in zip(L, L[1:]):
        connect(ax, l, r)
    for k, (pts, c) in enumerate(zip(L, [INK, BLUE, BLUE, ORANGE])):
        for i, pt in enumerate(pts):
            node(ax, *pt, f"$x_{i + 1}$" if k == 0 else "", color=c)
            if k:
                t = np.linspace(-1, 1, 40)
                ax.plot(pt[0] + 0.17 * t, pt[1] + 0.26 * (sigmoid(6 * t) - 0.5), color=c, lw=1.5, zorder=5)
    arrow(ax, L[3][0], (8, 0)), ax.text(7.8, 0, r"$\hat{y}$", fontsize=16, va="center")
    for x, t in [(1.15, "$W_1$"), (3.45, "$W_2$"), (5.75, "$W_3$")]:
        ax.text(x, -2.05, t, ha="center", fontsize=14)
    for x, t in [(0, "input $x$"), (2.3, "hidden $z_1$"), (4.6, "hidden $z_2$"), (6.9, "output")]:
        ax.text(x, 2.15, t, ha="center")
    save(fig, "mlp")


def loss_surfaces():
    def descend(E, w, rate, n):
        path = [w]
        for _ in range(n):
            path.append(path[-1] - rate * (E(path[-1] + 1e-5) - E(path[-1] - 1e-5)) / 2e-5)
        return np.array(path)

    wavy = lambda w: 0.12 * (w - 1) ** 2 + 0.7 * np.sin(2.4 * w) + 1.2
    flat = lambda w: 2.6 - 1.4 * sigmoid(3 * (w + 3)) - 1.1 * sigmoid(4 * (w - 2.5)) + 0.5 * np.maximum(w - 3.6, 0) ** 2
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
    ws = np.linspace(-4.5, 5, 500)
    for ax, E, runs, t in [(axs[0], lambda w: 0.13 * w ** 2 + 0.2, [(-4, 0.9, 25)], "Convex: one minimum"),
                           (axs[1], wavy, [(-4.2, 0.06, 40), (2.7, 0.06, 40)], "Local minima"),
                           (axs[2], flat, [(-3.9, 0.12, 40)], "Plateau: gradient near 0")]:
        ax.plot(ws, E(ws), color=GRAY)
        for start, rate, n in runs:
            path = descend(E, start, rate, n)
            ax.plot(path, E(path), "o-", color=BLUE, ms=4, lw=1)
            ax.plot(path[-1], E(path[-1]), "o", color=ORANGE, ms=9, zorder=4)
        ax.set(title=t, xlabel="$w$", yticks=[])
    axs[0].set_ylabel("$E(w)$")
    save(fig, "loss_surfaces")


def convolution():
    img = np.tile([0, 0, 1, 1, 1], (5, 1))
    filt = np.tile([-1, 0, 1], (3, 1))
    out = np.array([[(img[i:i + 3, j:j + 3] * filt).sum() for j in range(3)] for i in range(3)])
    fig, ax = canvas(9.4, 3.6, (-0.2, 11.6), (-4.1, 0.7))
    m = np.zeros((5, 5), bool)
    m[:3, :3] = True
    grid(ax, 0, 0, img, shade=m), grid(ax, 4.9, -0.7, filt, color=ORANGE), grid(ax, 8.6, -0.7, out, shade=np.eye(3)[[0]].T @ np.eye(3)[[0]] > 0, color=BLUE)
    ax.text(4.2, -1.75, "$*$", fontsize=22, ha="center", va="center"), ax.text(7.8, -1.75, "$=$", fontsize=20, ha="center", va="center")
    ax.text(1.75, 0.2, "image", ha="center"), ax.text(5.95, -0.5, "filter $W$", ha="center"), ax.text(9.65, -0.5, "feature map", ha="center")
    ax.text(7.4, -3.55, f"shaded patch: weighted sum = {out[0, 0]}", ha="center", color="#666666")
    save(fig, "convolution")


def pooling():
    fig, axs = canvas(9.4, 2.9, (-0.2, 6.2), (-3, 0.6), ncols=2)
    for ax, (r, c), t in [(axs[0], (0, 0), "original"), (axs[1], (1, 1), "feature shifted by one pixel")]:
        fmap = np.zeros((4, 4), int)
        fmap[r, c] = 9
        fmap[3, 2] = 4
        m = np.zeros((4, 4), bool)
        m[:2, :2] = True
        pooled = fmap.reshape(2, 2, 2, 2).max((1, 3))
        grid(ax, 0, 0, fmap, shade=m), grid(ax, 4.4, -0.7, pooled, shade=[[True, False], [False, False]], color=BLUE)
        ax.annotate("", (4.2, -1.4), (3, -1.4), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5)), ax.text(3.6, -1.2, "max", ha="center")
        ax.set_title(t)
    save(fig, "pooling")


def autoencoder():
    fig, ax = canvas(7.6, 4.2, (-0.9, 8.9), (-2.9, 2.8))
    L = [layer(5, 0), layer(3, 2), layer(2, 4), layer(3, 6), layer(5, 8)]
    for l, r in zip(L, L[1:]):
        connect(ax, l, r)
    for pts, c in zip(L, [INK, BLUE, ORANGE, BLUE, INK]):
        for pt in pts:
            node(ax, *pt, color=c)
    for x, t in [(0, "input $x$"), (4, "bottleneck $z$"), (8, r"reconstruction $\hat{x}$")]:
        ax.text(x, 2.4, t, ha="center")
    for a, b, t in [(-0.2, 3.5, "encoder"), (4.5, 8.2, "decoder")]:
        ax.plot([a, a, b, b], [-2.25, -2.35, -2.35, -2.25], color=GRAY, lw=1.3), ax.text((a + b) / 2, -2.7, t, ha="center")
    save(fig, "autoencoder")


def rnn_unrolled():
    fig, ax = canvas(9.6, 3.6, (-1.3, 11.3), (-2.1, 2.2))
    R = 0.42

    def column(x, n):
        node(ax, x, -1.5, f"$x_{n}$", r=R), node(ax, x, 0, f"$h_{n}$", r=R, color=BLUE), node(ax, x, 1.5, f"$z_{n}$", r=R, color=ORANGE)
        arrow(ax, (x, -1.5), (x, 0), r=R, color=INK), arrow(ax, (x, 0), (x, 1.5), r=R, color=INK)
        ax.text(x + 0.1, -0.8, "$W_x$", fontsize=11), ax.text(x + 0.1, 0.7, "$W_o$", fontsize=11)

    column(0, "t")
    ax.annotate("", (-0.3, 0.3), (-0.3, -0.3), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, connectionstyle="arc3,rad=-1.6", shrinkA=0, shrinkB=0))
    ax.text(-1.2, 0.42, "$W_h$", fontsize=11, color=BLUE, ha="center")
    ax.annotate("", (3.1, 0), (1.3, 0), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=2.5)), ax.text(2.2, 0.2, "unroll", ha="center")
    xs = [4.2, 6.2, 8.2]
    for x, n in zip(xs, "123"):
        column(x, n)
    for p in xs:
        arrow(ax, (p, 0), (p + 2, 0), r=R, color=BLUE, lw=1.8), ax.text(p + 1, 0.15, "$W_h$", fontsize=11, color=BLUE, ha="center")
    ax.text(10.2, 0, r"$\cdots$", fontsize=18, ha="center", va="center")
    save(fig, "rnn_unrolled")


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
       pca_vs_lda, ridge_vs_pcr, em_gmm, xor, xor_hidden, sigmoid_bumps, activation_derivatives,
       regression_network, gd_contours, ridge_penalty, lasso_penalty, gaussian_noise, concave,
       model_grid, change_of_basis, scatter_decomposition, pitcher_size, pls_matrices, ppca_generative,
       latent_graphs, perceptron, computational_graph, mlp, loss_surfaces, convolution, pooling,
       autoencoder, rnn_unrolled]

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for f in ALL:
        if not wanted or f.__name__ in wanted:
            f()
            print("drew", f.__name__)
