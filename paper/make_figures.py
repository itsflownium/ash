"""Draw the paper's figures from results/ and src/ash/calibrations/ (run from the repo root).

  python paper/make_figures.py
Writes paper/figures/*.pdf. Re-run after new results land; figures for missing data are skipped.
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "paper/figures"
os.makedirs(OUT, exist_ok=True)
ACCENT, ACCENT2, GREY, LIGHT, INK = "#2a78d6", "#86b6ef", "#8a8984", "#c8c7c2", "#2b2b29"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "axes.linewidth": 0.6,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.fontsize": 8, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
NAMES = {"TML-d24-varloop-research": "TML", "Ouro-1.4B-Thinking": "Ouro-1.4B",
         "Ouro-2.6B-Thinking": "Ouro-2.6B", "huginn-0125": "Huginn", "Inkling-2-Mini": "Inkling 2 Mini"}
ORDER = ["TML", "Ouro-1.4B", "Ouro-2.6B", "Huginn", "Inkling 2 Mini"]
short = lambda m: NAMES.get(m.split("/")[-1], m.split("/")[-1])


def load(pattern):
    out = {}
    for p in sorted(glob.glob(pattern)):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        m = d.get("model") or d.get("info", {}).get("model")
        if m:
            out[short(m)] = d
    return out


bench = load("results/bench_*.json")
cals = load("src/ash/calibrations/*.json")
pilots = load("results/pilot_*.json")
ordered = lambda d: [m for m in ORDER if m in d]


def bar_labels(ax, bars, fmt="{:.0f}", inside=False):
    for b in bars:
        w = b.get_width()
        ax.text(w * (0.98 if inside else 1) + (0 if inside else ax.get_xlim()[1] * 0.01), b.get_y() + b.get_height() / 2,
                fmt.format(w), va="center", ha="right" if inside else "left", fontsize=7.5,
                color="white" if inside else INK)


# ------------------------------------------------------------------ Fig: engine speed (fixed depth)
ms = ordered(bench)
if ms:
    fig, ax = plt.subplots(figsize=(3.4, 0.42 * len(ms) + 0.7))
    h = 0.36
    ys = range(len(ms))
    own = [bench[m].get("hf_ms_per_token", 0) for m in ms]
    ours = [bench[m].get("ash_off_ms_per_token", 0) for m in ms]
    b1 = ax.barh([y + h / 2 for y in ys], own, h, color=LIGHT, label="model's own generate()")
    b2 = ax.barh([y - h / 2 for y in ys], ours, h, color=ACCENT, label="ASH engine, fixed depth")
    xmax = max(own + ours) * 1.42
    ax.set_xlim(0, xmax)
    bar_labels(ax, b1); bar_labels(ax, b2)
    ax.text(xmax, -0.75, "speedup", ha="right", va="center", fontsize=7.5, color=GREY)
    for y, o, w in zip(ys, own, ours):
        if o and w:
            ax.text(xmax, y, f"{o / w:.1f}×", va="center", ha="right", fontsize=8.5, fontweight="bold", color=ACCENT)
    ax.set_yticks(list(ys), [f"{m}\n({bench[m]['passes']} passes)" for m in ms])
    ax.invert_yaxis()
    ax.set_xlabel("decode latency, ms per token (batch 1)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.savefig(f"{OUT}/engine_speed.pdf"); plt.close(fig)


# ------------------------------------------------------------------ Fig: gated speed (auto-mode choice)
def pick(res, ch):
    for r in res:
        if all(r.get(k) == ch.get(k) for k in ("mode", "kv_policy", "chunk", "thresholds", "use_mid", "use_stage0")):
            return r


ms = [m for m in ordered(cals) if (cals[m]["info"].get("automode") or {}).get("results")]
if ms:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.55 * len(ms) + 1.0))
    for ax, b in zip(axes, ("1", "8")):
        full, gated, notes = [], [], []
        for m in ms:
            am = cals[m]["info"]["automode"]
            res = am["results"]
            off = next(r for r in res if r["mode"] == "off")
            ch = am["choice"].get(b) or am["choice"].get(int(b))
            r = pick(res, ch) or off
            full.append(off["ms_per_token"][b]); gated.append(r["ms_per_token"][b])
            notes.append("full depth kept" if r is off else
                         f"{r['avg_passes']:.1f}/{off['avg_passes']:.0f} passes, ppl ×{r['ppl_ratio']:.3f}")
        h = 0.36
        ys = range(len(ms))
        ax.barh([y + h / 2 for y in ys], full, h, color=LIGHT, label="full depth")
        bg = ax.barh([y - h / 2 for y in ys], gated, h, color=ACCENT, label="ASH gated (auto mode)")
        ax.set_xlim(0, max(full) * 1.55)
        for y, f, g, n in zip(ys, full, gated, notes):
            ax.text(f + max(full) * 0.02, y + h / 2, f"{f:.0f}", va="center", fontsize=7.5, color=INK)
            ax.text(g + max(full) * 0.02, y - h / 2, f"{g:.0f}  ({100 * (1 - g / f):.0f}% faster)" if g < f else f"{g:.0f}",
                    va="center", fontsize=7.5, color=ACCENT if g < f else INK)
        ax.set_title(f"batch size {b}")
        ax.set_xlabel("ms per decode step")
        ax.set_yticks(list(ys), [f"{m}\n{n}" for m, n in zip(ms, notes)])
        ax.tick_params(axis="y", labelsize=7.2)
    axes[0].invert_yaxis()
    axes[1].invert_yaxis()
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.08), ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/gated_speed.pdf"); plt.close(fig)


# ------------------------------------------------------------------ Fig: matched false-stop compute (Checkpoint 2)
LABEL = {"ash": "ASH cascade", "hybrid": "ASH hybrid", "state": "state change", "b_cosine": "cosine change",
         "s0_ouro_exit": "Ouro exit gate", "s0_msg": "TML messages", "b_kl_prev": "logit KL (prev. pass)",
         "b_entropy": "entropy", "b_entropy_diff": "entropy change", "b_unconf": "confidence",
         "b_argmax_changed": "argmax change"}
ms = ordered(pilots)
if ms:
    nr = (len(ms) + 1) // 2
    fig, axes = plt.subplots(nr, 2, figsize=(7.0, 2.35 * nr + 0.4))
    axes = list(axes.flat)
    for ax in axes[len(ms):]:
        ax.axis("off")
    for ax, m in zip(axes, ms):
        p = pilots[m]
        rows = []
        for vn, tag in (("importance", ""), ("uniform", " (uniform)"), ("exact", " (all units)")):
            v = p["variants"].get(vn)
            if v and "ash:balanced" in v:
                rows.append((LABEL["ash"] + tag, v["ash:balanced"]["cost_ratio"], "ash"))
        v = p["variants"].get("importance", {})
        if "hybrid:balanced" in v:
            rows.append((LABEL["hybrid"], v["hybrid:balanced"]["cost_ratio"], "ash"))
        for k, r in (p.get("baselines") or {}).items():
            if k in LABEL and "balanced" in r and k != "b_argmax_changed":
                rows.append((LABEL[k], r["balanced"]["cost_ratio"], "free" if k in ("state", "b_cosine", "s0_ouro_exit", "s0_msg") else "coda"))
        rows.sort(key=lambda t: t[1])
        col = {"ash": ACCENT, "free": GREY, "coda": LIGHT}
        ax.barh([r[0] for r in rows], [r[1] for r in rows], color=[col[r[2]] for r in rows], height=0.7)
        for i, r in enumerate(rows):
            ax.text(r[1] + 0.01, i, f"{r[1]:.2f}", va="center", fontsize=6.8, color=INK)
        ax.axvline(1.0, color=GREY, lw=0.6, ls="--")
        ax.set_xlim(0, max(1.22, max(r[1] for r in rows) + 0.14))
        ax.invert_yaxis()
        ax.set_title(m)
        ax.tick_params(axis="y", labelsize=6.8)
        ax.set_xlabel("compute vs full depth")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=ACCENT, label="ASH"), Patch(color=GREY, label="free / near-free baseline"),
                        Patch(color=LIGHT, label="baseline that runs the coda + head per check")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{OUT}/matched_compute.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Fig: out-of-sample AUROC
if ms:
    nr = (len(ms) + 1) // 2
    fig, axes = plt.subplots(nr, 2, figsize=(7.0, 2.2 * nr + 0.2))
    axes = list(axes.flat)
    for ax in axes[len(ms):]:
        ax.axis("off")
    for ax, m in zip(axes, ms):
        p = pilots[m]
        v = p["variants"]["importance"]["auroc_eval"]
        rows = [(f"ASH {k}", a, "ash") for k, a in v.items() if a == a]
        for k, r in (p.get("baselines") or {}).items():
            if k in LABEL and r.get("auroc_eval") == r.get("auroc_eval"):
                rows.append((LABEL[k], r["auroc_eval"], "free" if k in ("state", "b_cosine", "s0_ouro_exit", "s0_msg") else "coda"))
        rows.sort(key=lambda t: -t[1])
        col = {"ash": ACCENT, "free": GREY, "coda": LIGHT}
        ax.barh([r[0] for r in rows], [r[1] - 0.5 for r in rows], left=0.5, color=[col[r[2]] for r in rows], height=0.7)
        for i, r in enumerate(rows):
            ax.text(r[1] + 0.005, i, f"{r[1]:.2f}", va="center", fontsize=6.8, color=INK)
        ax.set_xlim(0.5, 1.02)
        ax.invert_yaxis()
        ax.set_title(m)
        ax.tick_params(axis="y", labelsize=6.8)
        ax.set_xlabel("AUROC (benchmark text)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/auroc.pdf"); plt.close(fig)

print("figures:", sorted(os.listdir(OUT)))
