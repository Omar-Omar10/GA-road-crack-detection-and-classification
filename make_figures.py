"""Figures of the paper produced from the JSON files written in outputs/results/.

  - accuracy / loss curves of a final training           (Fig. 6, Fig. 7)
  - confusion matrix on the test set                     (Fig. 8)
  - F1-score per backbone and optimizer                  (Fig. 9)
  - mean +- SD over five runs                            (Fig. 10)
  - ablation study                                       (Fig. 11)
  - GA convergence (best and mean fitness per generation)
"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C

plt.rcParams.update({"font.family": "serif", "font.size": 10, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"bfgs": "#7f7f7f", "adam": "#1f4e79", "sgd": "#c55a11"}
NAMES = {"alexnet": "AlexNet", "inception_v3": "Inception-V3", "vgg16": "VGG16",
         "mobilenet_v3": "MobileNet-V3", "resnet50": "ResNet50"}


def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(str(C.RESULT_DIR / pattern)))]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", C.FIG_DIR / name)


def curves(res):
    h = res["history"]
    if not h.get("loss"):
        return
    ep = np.arange(1, len(h["loss"]) + 1)
    tag = f"{res['backbone']}_{res['optimizer']}"
    for key, lab in (("accuracy", "Accuracy"), ("loss", "Loss")):
        fig, ax = plt.subplots(figsize=(4.2, 3.1))
        ax.plot(ep, h[key], label="Training")
        ax.plot(ep, h["val_" + key], label="Validation")
        ax.set_xlabel("Epoch"); ax.set_ylabel(lab); ax.legend(frameon=False)
        save(fig, f"{key}_{tag}.png")


def confusion(res):
    t = res["test"]
    cm = np.array([[t["tp"], t["fn"]], [t["fp"], t["tn"]]])     # rows: true Crack / No crack
    fig, ax = plt.subplots(figsize=(3.8, 3.1))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({100 * cm[i, j] / cm[i].sum():.2f}%)", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Crack", "No crack"]); ax.set_yticks([0, 1], ["Crack", "No crack"])
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    fig.colorbar(im, ax=ax, label="Number of images")
    save(fig, f"confusion_{res['backbone']}_{res['optimizer']}.png")


def f1_by_optimizer(results):
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    x, w = np.arange(len(C.BACKBONES)), 0.26
    for i, opt in enumerate(C.OPTIMIZERS):
        vals = []
        for bb in C.BACKBONES:
            r = [r for r in results if r["backbone"] == bb and r["optimizer"] == opt]
            vals.append(100 * r[0]["test"]["f1"] if r else np.nan)
        ax.bar(x + (i - 1) * w, vals, w, label=opt.upper() if opt != "adam" else "Adam",
               color=COL[opt], edgecolor="black", lw=0.4)
    ax.set_xticks(x, [NAMES[b] for b in C.BACKBONES]); ax.set_ylabel("Test F1-score (%)")
    ax.set_ylim(bottom=max(0, np.nanmin([100 * r["test"]["f1"] for r in results]) - 2))
    ax.legend(title="Optimizer", ncol=3, frameon=False)
    save(fig, "f1_by_optimizer.png")


def ga_convergence():
    runs = load("ga_*.json")
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    for r in runs:
        if r["optimizer"] != "adam":
            continue
        g = [h["generation"] for h in r["history"]]
        ax.plot(g, [h["best_fitness"] for h in r["history"]], label=NAMES[r["backbone"]])
    ax.set_xlabel("Generation"); ax.set_ylabel("Best fitness (α × F1, validation)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "ga_convergence_adam.png")


def stats_plot():
    stats = load("stats_*.json")
    if not stats:
        return
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    keys = ["accuracy", "sensitivity", "specificity", "f1"]
    x, w = np.arange(len(stats)), 0.2
    for i, k in enumerate(keys):
        ax.bar(x + (i - 1.5) * w, [s["ga"][k]["mean"] for s in stats], w,
               yerr=[s["ga"][k]["sd"] for s in stats], capsize=2, label=k.capitalize(),
               edgecolor="black", lw=0.4)
    ax.set_xticks(x, [f"{NAMES[s['backbone']]}\n({s['optimizer']})" for s in stats], fontsize=8)
    ax.set_ylabel("Test score (%), mean ± SD"); ax.legend(ncol=4, frameon=False, fontsize=8)
    save(fig, "five_runs.png")


def ablation_plot():
    for ab in load("ablation_*.json"):
        names = list(ab)
        m = [ab[n]["f1"]["mean"] for n in names]; s = [ab[n]["f1"]["sd"] for n in names]
        fig, ax = plt.subplots(figsize=(5.5, 3.1))
        ax.bar(names, m, 0.55, yerr=s, capsize=3, edgecolor="black", lw=0.4)
        for i, n in enumerate(names):
            ax.text(i, m[i] + s[i] + 0.05, f"{m[i]:.2f}\n({ab[n]['delta_f1_vs_A0']:+.2f})",
                    ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("Test F1-score (%), mean ± SD")
        save(fig, "ablation.png")


def main():
    C.ensure_dirs()
    finals = load("final_ga_*_s42.json")
    for r in finals:
        curves(r)
        confusion(r)
    if finals:
        f1_by_optimizer(finals)
    ga_convergence()
    stats_plot()
    ablation_plot()


if __name__ == "__main__":
    main()
