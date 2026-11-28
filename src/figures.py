"""Make every figure and summary table from results/*.jsonl (never from memory).

    python -m src.figures --phase 1        # Fig. 1, Fig. 1b, sanity checks, RQ1 summary
    python -m src.figures --phase 1 --smoke

Figures are written as vector PDF (for the report) + PNG (for the README) to
figures/. Style rules: one y-axis, units on axes, error bars = std over seeds,
categorical colours validated for colour-blind separation, and every series
also has its own marker + line style so the figure survives greyscale printing.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

from src.data import short_name
from src.utils import base_argparser, config_from_args, mean_std, out_path, read_jsonl

# Categorical slots 1-4 (validated: CVD dE >= 11.8; contrast WARN -> we always direct-label).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
LINESTYLES = ["-", "--", ":", "-."]
TEXT, TEXT_2, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
    return plt


def _save(fig, cfg, name):
    for ext in ("pdf", "png"):
        fig.savefig(out_path(cfg, "figures", f"{name}.{ext}"), dpi=200)
    print(f"wrote figures/{name}.pdf/.png")


def _direct_labels(ax, x_end: float, ends: list[list], min_gap: float) -> None:
    """Label each line at its right end; nudge labels apart (in data units) so they never collide,
    keeping their vertical order equal to the order of the line ends."""
    ends = sorted(ends, key=lambda e: e[0])
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for y, (_, name) in zip(ys, ends):
        ax.annotate(name, (x_end, y), xytext=(8, 0), textcoords="offset points",
                    color=TEXT, fontsize=8, va="center")


def latest(rows: list[dict], key_fields: tuple[str, ...]) -> list[dict]:
    """Results files are append-only; keep the LAST row for each setting (= the latest run)."""
    out: "OrderedDict[tuple, dict]" = OrderedDict()
    for r in rows:
        out[tuple(r.get(k) for k in key_fields)] = r
    return list(out.values())


# ----------------------------------------------------------------------------
# Phase 1
# ----------------------------------------------------------------------------
def phase1(cfg: dict, smoke: bool) -> None:
    prefix = "smoke_" if smoke else ""
    res = out_path(cfg, "results", "")
    rows = read_jsonl(res / f"{prefix}eps_sweep.jsonl")
    sweep = latest([r for r in rows if r["exp"] == "eps_sweep"], ("model", "seed", "attack", "eps_255"))
    cross = latest([r for r in rows if r["exp"] == "crosscheck"], ("model", "seed", "eps_255"))
    unb = latest([r for r in rows if r["exp"] == "sanity_unbounded"], ("model", "seed"))
    attacks = cfg["eps_sweep"]["attacks"]
    seeds = sorted({r["seed"] for r in sweep})
    eps_vals = sorted({r["eps_255"] for r in sweep if r["attack"] != "clean"})

    def acc(attack, e, seed):
        for r in sweep:
            if r["attack"] == attack and r["seed"] == seed and r["eps_255"] == (0 if attack == "clean" else e):
                return r["robust_acc"]
        return None

    # ---------------- sanity checks (rigor checklist) ----------------
    TOL = 0.5  # percentage points: PGD has a random start, tiny reversals are noise
    checks = []
    for s in seeds:
        for e in eps_vals:
            f, p10, p50 = acc("FGSM", e, s), acc("PGD-10", e, s), acc("PGD-50", e, s)
            if None not in (f, p10, p50):
                checks.append((f"seed {s} eps {e}: PGD-50 <= PGD-10 <= FGSM", p50 <= p10 + TOL and p10 <= f + TOL,
                               f"{p50:.2f} / {p10:.2f} / {f:.2f}"))
        for a in attacks:
            seq = [acc(a, e, s) for e in eps_vals]
            if None not in seq:
                ok = all(b <= a_ + TOL for a_, b in zip(seq, seq[1:]))
                checks.append((f"seed {s} {a}: accuracy non-increasing in eps", ok, " > ".join(f"{v:.1f}" for v in seq)))
    for r in cross:
        checks.append((f"seed {r['seed']} eps {r['eps_255']}: our PGD vs torchattacks within 1 pt",
                       r["abs_diff"] <= 1.0, f"{r['ours_acc']:.2f} vs {r['torchattacks_acc']:.2f}"))
    for r in unb:
        checks.append((f"seed {r['seed']}: unbounded PGD reaches ~0% (<= 1%)", r["robust_acc"] <= 1.0,
                       f"{r['robust_acc']:.2f}%"))
    n_fail = sum(not ok for _, ok, _ in checks)
    print(f"\nSanity checks: {len(checks) - n_fail}/{len(checks)} pass")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")

    # ---------------- summary table (mean +- std over seeds) ----------------
    lines = [f"# RQ1 summary ({prefix or 'final'}; {len(seeds)} seed(s): {seeds}; "
             f"n = {sweep[0]['n'] if sweep else '?'} test images)\n",
             "| Attack | " + " | ".join(f"ε={e}/255" for e in eps_vals) + " |",
             "|---|" + "---|" * len(eps_vals)]
    clean_vals = [acc("clean", 0, s) for s in seeds]
    m, sd = mean_std([v for v in clean_vals if v is not None]) if clean_vals else (0, 0)
    lines.insert(1, f"Clean accuracy on the subset: **{m:.2f} ± {sd:.2f}%**\n")
    for a in attacks:
        cells = []
        for e in eps_vals:
            vals = [v for v in (acc(a, e, s) for s in seeds) if v is not None]
            mm, ss = mean_std(vals)
            cells.append(f"{mm:.2f} ± {ss:.2f}")
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    try:
        train_rows = latest([r for r in read_jsonl(res / f"{prefix}train.jsonl") if not r["adv"]],
                            ("model", "seed", "adv"))
        tr = [r for r in train_rows if r["model"] == cfg["eps_sweep"]["model"]]
        if tr:
            m, sd = mean_std([r["clean_acc"] for r in tr])
            ms, sds = mean_std([r["stop_acc"] for r in tr])
            lines.append(f"\nFull test set (12,630 images), {len(tr)} seed(s): clean accuracy **{m:.2f} ± {sd:.2f}%**, "
                         f"Stop-class accuracy {ms:.2f} ± {sds:.2f}%.")
    except FileNotFoundError:
        pass
    lines.append(f"\nSanity checks: {len(checks) - n_fail}/{len(checks)} pass.")
    summary = out_path(cfg, "results", "tables", f"{prefix}rq1_summary.md")
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---------------- Fig. 1: robust accuracy vs eps ----------------
    plt = _style()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    x = np.array(eps_vals, dtype=float)
    if any(v is not None for v in clean_vals):
        cm, _ = mean_std([v for v in clean_vals if v is not None])
        ax.hlines(cm, x[0] * 0.8, x[-1] * 1.05, color=TEXT_2, lw=1, ls=(0, (1, 2)))
        ax.annotate(f"clean {cm:.1f}%", (x[-1], cm), xytext=(8, 0), textcoords="offset points",
                    color=TEXT_2, fontsize=8, va="center")
    ends = []
    for i, a in enumerate(attacks):
        stats = [mean_std([v for v in (acc(a, e, s) for s in seeds) if v is not None]) for e in eps_vals]
        mu, sd = np.array([s[0] for s in stats]), np.array([s[1] for s in stats])
        ax.errorbar(x, mu, yerr=sd, color=SERIES[i], marker=MARKERS[i], ls=LINESTYLES[i],
                    capsize=3, label=a, markeredgecolor="white", markeredgewidth=1)
        ends.append([mu[-1], a])
    _direct_labels(ax, x[-1], ends, min_gap=6.0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [f"{int(e)}" for e in x])
    ax.set_xlabel("ε (L∞ budget, in /255 intensity levels)")
    ax.set_ylabel("Robust accuracy (%)")
    ax.set_ylim(-2, 102)
    ax.set_xlim(x[0] * 0.8, x[-1] * 1.9)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"ResNet-18 on GTSRB: accuracy under attack (mean ± std, {len(seeds)} seeds)", loc="left")
    _save(fig, cfg, f"{prefix}fig1_eps")
    plt.close(fig)

    # ---------------- Fig. 1b: qualitative examples ----------------
    ex_path = res / "examples" / f"{prefix}fig1b_examples.npz"
    if ex_path.exists():
        z = np.load(ex_path)
        clean, adv = z["clean"].astype(np.float32), z["adv"].astype(np.float32)
        pert = np.clip((adv - clean) * 10 + 0.5, 0, 1)  # amplified x10, centred on grey
        n = len(clean)
        fig, axes = plt.subplots(3, n, figsize=(n * 1.05, 4.0))
        rows_ = [(clean, z["pred_clean"], "clean"), (pert, None, "perturbation ×10"), (adv, z["pred_adv"], "adversarial")]
        for r, (imgs, preds, title) in enumerate(rows_):
            for j in range(n):
                a_ = axes[r, j]
                a_.imshow(imgs[j].transpose(1, 2, 0))
                a_.set_xticks([]); a_.set_yticks([]); a_.grid(False)
                for sp in a_.spines.values():
                    sp.set_visible(False)
                if preds is not None:
                    wrong = int(preds[j]) != int(z["labels"][j])
                    a_.set_title(("✗ " if wrong else "") + short_name(int(preds[j]), 13), fontsize=6.5, color=TEXT)
            axes[r, 0].set_ylabel(title, fontsize=8, color=TEXT)
        fig.suptitle(f"PGD-{int(z['steps'])}, ε = {int(z['eps_255'])}/255 (labels = model prediction; ✗ = wrong)",
                     fontsize=9, x=0.01, ha="left", color=TEXT)
        fig.tight_layout()
        _save(fig, cfg, f"{prefix}fig1b_examples")
        plt.close(fig)


def main() -> None:
    ap = base_argparser("Regenerate figures and tables from results/*.jsonl")
    ap.add_argument("--phase", type=int, required=True)
    args = ap.parse_args()
    cfg = config_from_args(args)
    if args.phase == 1:
        cfg = config_from_args(type(args)(**{**vars(args), "config": [*args.config, "configs/eps_sweep.yaml"]}))
        phase1(cfg, args.smoke)
    else:
        raise SystemExit(f"phase {args.phase} figures not implemented yet")


if __name__ == "__main__":
    main()
