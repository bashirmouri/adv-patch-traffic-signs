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
    # no timestamps in the metadata -> re-running the script gives byte-identical files
    fig.savefig(out_path(cfg, "figures", f"{name}.pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out_path(cfg, "figures", f"{name}.png"), dpi=200, metadata={"Software": None})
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


# ----------------------------------------------------------------------------
# Phase 2
# ----------------------------------------------------------------------------
def _fmt(vals: list[float]) -> str:
    if not vals:
        return "—"
    m, s = mean_std(vals)
    return f"{m:.1f} ± {s:.1f}" if len(vals) > 1 else f"{m:.1f}"


def phase2(cfg: dict, smoke: bool) -> None:
    from src.eot import TRANSFORM_TYPES

    prefix = "smoke_" if smoke else ""
    res = out_path(cfg, "results", "")
    rows = latest([r for r in read_jsonl(res / f"{prefix}patch.jsonl") if r["exp"] == "patch_eval"],
                  ("model", "seed", "patch_type", "size", "condition"))
    sizes = cfg["patch"]["sizes"]
    seeds = sorted({r["seed"] for r in rows})

    def vals(ptype, size, cond, metric):
        return [r[metric] for r in rows if r["patch_type"] == ptype and abs(r["size"] - size) < 1e-9
                and r["condition"] == cond]

    def m(ptype, size, cond, metric):
        v = vals(ptype, size, cond, metric)
        return mean_std(v)[0] if v else None

    # ---------------- sanity checks ----------------
    checks = []
    for r in rows:
        if r["umr"] + 1e-9 < r["tsr"]:
            checks.append((f"UMR >= TSR ({r['patch_type']} {r['size']} {r['condition']} s{r['seed']})", False, ""))
    checks.append(("UMR >= TSR for every row (TSR counts a subset of UMR's errors)", not checks, f"{len(rows)} rows"))
    none_clean = m("none", 0.0, "none", "umr")
    if none_clean is not None:
        checks.append(("no patch, no transform: Stop correctly classified (UMR <= 2%)", none_clean <= 2.0,
                       f"UMR {none_clean:.2f}%"))
    # Gate (PDF "done when"): the 10% patch must clearly beat both controls. For the other
    # sizes a failure is a RESULT (the patch is too small), not a bug -> reported as notes.
    notes = []
    for f in sizes:
        adv, noise, grey = m("adv_eot", f, "eot", "tsr"), m("noise", f, "eot", "tsr"), m("grey", f, "eot", "tsr")
        if None not in (adv, noise, grey):
            item = (f"{f:.0%}: adversarial TSR > both controls + 5 pts (EOT eval)", adv > max(noise, grey) + 5,
                    f"{adv:.1f} vs noise {noise:.1f} / grey {grey:.1f}")
            (checks if abs(f - 0.10) < 1e-9 else notes).append(item)
    for f in cfg["patch"]["no_eot_sizes"]:
        a, b = m("adv_eot", f, "eot", "tsr"), m("adv_noeot", f, "eot", "tsr")
        if None not in (a, b):
            checks.append((f"{f:.0%}: EOT patch more robust than no-EOT patch under transforms", a > b,
                           f"{a:.1f} vs {b:.1f}"))
    n_fail = sum(not ok for _, ok, _ in checks)
    print(f"\nSanity checks: {len(checks) - n_fail}/{len(checks)} pass")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    for name, ok, detail in notes:
        print(f"  [NOTE: {'yes' if ok else 'no'}] {name}  ({detail})")

    # ---------------- Table 1 + ablation + breakdown ----------------
    hdr = "| | " + " | ".join(f"{f:.0%}" for f in sizes) + " |"
    sep = "|---|" + "---|" * len(sizes)
    def row(label, ptype, cond, metric):
        return f"| {label} | " + " | ".join(_fmt(vals(ptype, f, cond, metric)) for f in sizes) + " |"
    n_imgs = next((r["n"] for r in rows if r["condition"] == "none"), "?")
    n_eot = next((r["n"] for r in rows if r["condition"] == "eot"), "?")
    L = [f"# RQ2: universal targeted patch, Stop → Speed 80 ({prefix or 'final'}; seeds {seeds}; "
         f"stop_test n = {n_imgs}, EOT eval n = {n_eot} image×draw pairs; mean ± std over seeds, %)\n",
         "## Table 1\n", hdr, sep,
         row("Adversarial patch, no transform — TSR", "adv_eot", "none", "tsr"),
         row("Adversarial patch, EOT eval — TSR", "adv_eot", "eot", "tsr"),
         row("Adversarial patch, EOT eval — UMR", "adv_eot", "eot", "umr"),
         row("Random-noise patch, EOT eval — UMR", "noise", "eot", "umr"),
         row("Grey patch, EOT eval — UMR", "grey", "eot", "umr"),
         row("Random-noise patch, EOT eval — TSR", "noise", "eot", "tsr"),
         row("Grey patch, EOT eval — TSR", "grey", "eot", "tsr"),
         f"\nNo patch (transforms only), EOT eval — UMR: **{_fmt(vals('none', 0.0, 'eot', 'umr'))}** "
         f"(baseline misclassification caused by the viewing conditions alone); "
         f"no patch, no transform — UMR: {_fmt(vals('none', 0.0, 'none', 'umr'))}.\n",
         "## Ablation: optimised with vs without EOT\n",
         "| Patch | TSR, no transform | TSR, EOT eval |", "|---|---|---|"]
    for f in cfg["patch"]["no_eot_sizes"]:
        L.append(f"| {f:.0%}, with EOT | {_fmt(vals('adv_eot', f, 'none', 'tsr'))} | {_fmt(vals('adv_eot', f, 'eot', 'tsr'))} |")
        L.append(f"| {f:.0%}, without EOT | {_fmt(vals('adv_noeot', f, 'none', 'tsr'))} | {_fmt(vals('adv_noeot', f, 'eot', 'tsr'))} |")
    L += ["\n## Per-transform breakdown (TSR, one transform type at a time)\n",
          "| Patch | " + " | ".join(TRANSFORM_TYPES) + " |", "|---|" + "---|" * len(TRANSFORM_TYPES)]
    for f in sizes:
        L.append(f"| EOT {f:.0%} | " + " | ".join(_fmt(vals("adv_eot", f, f"only:{t}", "tsr")) for t in TRANSFORM_TYPES) + " |")
    for f in cfg["patch"]["no_eot_sizes"]:
        L.append(f"| no-EOT {f:.0%} | " + " | ".join(_fmt(vals("adv_noeot", f, f"only:{t}", "tsr")) for t in TRANSFORM_TYPES) + " |")
    L.append("| no patch (UMR) | " + " | ".join(_fmt(vals("none", 0.0, f"only:{t}", "umr")) for t in TRANSFORM_TYPES) + " |")
    L.append(f"\nSanity checks: {len(checks) - n_fail}/{len(checks)} pass.")
    (out_path(cfg, "results", "tables", f"{prefix}rq2_summary.md")).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    plt = _style()
    # ---------------- Fig. 3: robustness to rotation and scale ----------------
    pe = cfg["patch_eval"]
    f10 = 0.10
    series = [("adv_eot", "tsr", "EOT patch (10%)"), ("adv_noeot", "tsr", "no-EOT patch (10%)"),
              ("noise", "tsr", "random-noise patch (10%)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, (kind, sweep, train_rng, xlabel) in zip(axes, [
            ("rotation", pe["rotation_sweep"], (-cfg["eot"]["rotation_deg"], cfg["eot"]["rotation_deg"]), "Rotation (degrees)"),
            ("scale", pe["scale_sweep"], tuple(cfg["eot"]["scale"]), "Scale (1 = original size)")]):
        ax.axvspan(*train_rng, color=GRID, alpha=0.6, lw=0)
        ax.text(sum(train_rng) / 2, 101, "EOT training range", ha="center", va="bottom", fontsize=7, color=TEXT_2)
        ends = []
        for i, (ptype, metric, label) in enumerate(series):
            stats = [vals(ptype, f10, f"{kind}={v}", metric) for v in sweep]
            if not any(stats):
                continue
            xs_ = [v for v, s in zip(sweep, stats) if s]
            mu = np.array([mean_std(s)[0] for s in stats if s])
            sd = np.array([mean_std(s)[1] for s in stats if s])
            ax.plot(xs_, mu, color=SERIES[i], marker=MARKERS[i], ls=LINESTYLES[i], label=label,
                    markeredgecolor="white", markeredgewidth=1, markersize=5)
            ax.fill_between(xs_, mu - sd, mu + sd, color=SERIES[i], alpha=0.15, lw=0)
        ax.set_xlabel(xlabel)
        ax.set_ylim(-2, 108)
    axes[0].set_ylabel("Targeted success rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Fig. 3: patch robustness to viewing changes (stop_test, mean ± std over {len(seeds)} seeds)",
                 x=0.01, ha="left", fontsize=9.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7.5, frameon=False)
    _save(fig, cfg, f"{prefix}fig3_robustness")
    plt.close(fig)

    # ---------------- Fig. 2: patches and patched Stop signs ----------------
    ex_path = res / "examples" / f"{prefix}fig2_examples.npz"
    if ex_path.exists():
        z = np.load(ex_path)
        keys = sorted([k[6:] for k in z.files if k.startswith("patch_")], key=int)
        k = len(z["clean_eot"])
        fig, axes = plt.subplots(len(keys) + 1, k + 1, figsize=((k + 1) * 1.05, (len(keys) + 1) * 1.25))
        def show(a, img, title=None):
            a.imshow(np.clip(img.astype(np.float32), 0, 1).transpose(1, 2, 0), interpolation="nearest")
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(False)
            if title:
                a.set_title(title, fontsize=6.5, color=TEXT)
        axes[0, 0].axis("off")
        axes[0, 0].text(0.5, 0.5, "no patch", ha="center", va="center", fontsize=8, color=TEXT_2)
        for j in range(k):
            show(axes[0, j + 1], z["clean_eot"][j], short_name(int(z["pred_clean_eot"][j])))
        for r, key in enumerate(keys, start=1):
            show(axes[r, 0], z[f"patch_{key}"])
            axes[r, 0].set_ylabel(f"{key}% patch", fontsize=8, color=TEXT)
            for j in range(k):
                p = int(z[f"pred_{key}"][j])
                show(axes[r, j + 1], z[f"img_{key}"][j], ("✓ " if p == cfg["data"]["target_class"] else "") + short_name(p))
        fig.suptitle("Fig. 2: universal patches (seed 0) on held-out Stop signs under a random viewing condition\n"
                     "(title = prediction; ✓ = attacker's target, Speed 80)", x=0.01, ha="left", fontsize=8.5, color=TEXT)
        fig.tight_layout()
        _save(fig, cfg, f"{prefix}fig2_patches")
        plt.close(fig)


def main() -> None:
    ap = base_argparser("Regenerate figures and tables from results/*.jsonl")
    ap.add_argument("--phase", type=int, required=True)
    args = ap.parse_args()
    extra = {1: "configs/eps_sweep.yaml", 2: "configs/patch.yaml"}
    if args.phase not in extra:
        raise SystemExit(f"phase {args.phase} figures not implemented yet")
    args.config = [*args.config, extra[args.phase]]
    cfg = config_from_args(args)
    {1: phase1, 2: phase2}[args.phase](cfg, args.smoke)


if __name__ == "__main__":
    main()
