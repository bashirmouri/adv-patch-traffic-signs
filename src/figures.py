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


# ----------------------------------------------------------------------------
# Phase 3 (+ Phase 2 convergence check)
# ----------------------------------------------------------------------------
NICE = {"resnet18_s0": "ResNet-18 s0", "resnet18_s1": "ResNet-18 s1", "resnet18_s2": "ResNet-18 s2",
        "mobilenetv2_s0": "MobileNetV2", "vgg11_s0": "VGG-11", "ensemble": "Ensemble (R18+MBv2)",
        "noise_control": "noise control", "no_patch": "no patch"}


def convergence_table(cfg: dict, prefix: str) -> list[str]:
    """Original 5% seed-0 patch vs the two re-optimised variants (same fixed draws)."""
    res = out_path(cfg, "results", "")
    path = res / f"{prefix}convergence.jsonl"
    if not path.exists():
        return []
    c = cfg["convergence"]
    conv = latest([r for r in read_jsonl(path) if r["exp"] == "convergence_eval"], ("variant", "condition"))
    orig = latest([r for r in read_jsonl(res / f"{prefix}patch.jsonl") if r["exp"] == "patch_eval"
                   and r["patch_type"] == "adv_eot" and r["seed"] == c["seed"] and abs(r["size"] - c["size"]) < 1e-9
                   and r["condition"] in ("none", "eot")], ("condition",))
    L = [f"\n## Convergence check: {c['size']:.0%} patch, seed {c['seed']} (single seed; same fixed draws)\n",
         "| Variant | iterations | parameterisation | TSR, no transform | TSR, EOT eval | UMR, EOT eval | saturated pixels |",
         "|---|---|---|---|---|---|---|"]
    o = {r["condition"]: r for r in orig}
    if "none" in o and "eot" in o:
        L.append(f"| original (Phase 2) | {cfg['patch']['iters']} | clamp (lr {cfg['patch']['lr']}) | "
                 f"{o['none']['tsr']:.1f} | {o['eot']['tsr']:.1f} | {o['eot']['umr']:.1f} | see Phase 2 |")
    for v in c["variants"]:
        r = {x["condition"]: x for x in conv if x["variant"] == v["name"]}
        if "none" in r and "eot" in r:
            L.append(f"| {v['name']} | {v['iters']} | {v['param']} (lr {v['lr']}) | {r['none']['tsr']:.1f} | "
                     f"{r['eot']['tsr']:.1f} | {r['eot']['umr']:.1f} | {r['eot']['saturated_pct']:.0f}% |")
    return L


def phase3(cfg: dict, smoke: bool) -> None:
    prefix = "smoke_" if smoke else ""
    res = out_path(cfg, "results", "")
    rows = latest([r for r in read_jsonl(res / f"{prefix}transfer.jsonl") if r["exp"] == "transfer_eval"],
                  ("source", "target", "condition"))
    t = cfg["transfer"]
    targets = [f"{m}_s{s}" for m, s in t["targets"]]
    sources = [f"resnet18_s{s}" for s in cfg["seeds"]] + [f"{m}_s{t['seed']}" for m in t["source_models"]] + ["ensemble"]
    have_t = [x for x in targets if any(r["target"] == x for r in rows)]
    have_s = [x for x in sources if any(r["source"] == x for r in rows)]

    def get(src, tgt, cond="eot"):
        for r in rows:
            if r["source"] == src and r["target"] == tgt and r["condition"] == cond:
                return r
        return None

    # ---------------- checks ----------------
    checks = []
    p2 = res / f"{prefix}patch.jsonl"
    if p2.exists():
        p2rows = latest([r for r in read_jsonl(p2) if r["exp"] == "patch_eval" and r["patch_type"] == "adv_eot"
                         and abs(r["size"] - t["size"]) < 1e-9], ("seed", "condition"))
        for s in cfg["seeds"]:
            a = get(f"resnet18_s{s}", f"resnet18_s{s}")
            b = next((r for r in p2rows if r["seed"] == s and r["condition"] == "eot"), None)
            if a and b:
                checks.append((f"white-box R18 s{s} reproduces Phase 2 exactly (paired draws)",
                               abs(a["tsr"] - b["tsr"]) < 1e-9, f"{a['tsr']:.2f} vs {b['tsr']:.2f}"))
    for tgt in have_t:
        r = get("noise_control", tgt)
        if r:
            checks.append((f"noise control never transfers to {tgt} (TSR <= 1%)", r["tsr"] <= 1.0, f"{r['tsr']:.2f}%"))
        r = get("no_patch", tgt, "none")
        if r:
            checks.append((f"{tgt}: clean Stop signs correct without patch (UMR <= 2%)", r["umr"] <= 2.0,
                           f"{r['umr']:.2f}%"))
    n_fail = sum(not ok for _, ok, _ in checks)
    print(f"\nSanity checks: {len(checks) - n_fail}/{len(checks)} pass")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")

    # ---------------- Table 2 ----------------
    def table(cond, title):
        L = [f"\n## {title}\n", "| Source ↓ / target → | " + " | ".join(NICE.get(x, x) for x in have_t) + " |",
             "|---|" + "---|" * len(have_t)]
        for src in have_s + ["noise_control", "no_patch"]:
            cells = []
            for tgt in have_t:
                r = get(src, tgt, cond)
                if r is None:
                    cells.append("—")
                elif r["white_box"]:
                    cells.append(f"**{r['tsr']:.1f}** (wb)")
                else:
                    cells.append(f"{r['tsr']:.1f}")
            L.append(f"| {NICE.get(src, src)} | " + " | ".join(cells) + " |")
        return L

    L = [f"# RQ3: transferability of the {t['size']:.0%} EOT patch (TSR %, stop_test; {prefix or 'final'}; "
         f"single seed per source; wb = white-box)\n"]
    L += table("eot", "Table 2: TSR under random viewing conditions (EOT eval, n = 2,700)")
    L.append("\n*no patch* = the clean Stop sign under the same viewing conditions: the floor that the "
             "transforms alone produce.")
    L += table("none", "Table 2b: TSR without transforms (n = 270)")

    def mean_of(pairs):
        v = [get(a, b)["tsr"] for a, b in pairs if get(a, b)]
        return (mean_std(v), len(v)) if v else ((float("nan"), 0.0), 0)

    r18 = [f"resnet18_s{s}" for s in cfg["seeds"]]
    wb = [(x, x) for x in r18] + [(f"{m}_s{t['seed']}", f"{m}_s{t['seed']}") for m in t["source_models"]]
    same_arch = [(a, b) for a in r18 for b in r18 if a != b]
    cross_arch = [(a, b) for a in have_s if a != "ensemble" for b in have_t if a.split("_")[0] != b.split("_")[0]]
    (wm, ws), wn = mean_of(wb)
    (sm, ss), sn = mean_of(same_arch)
    (cm, cs), cn = mean_of(cross_arch)
    L += ["\n## Summary (EOT eval TSR, mean ± std over (source, target) pairs)\n",
          f"- White-box (diagonal), {wn} pairs: **{wm:.1f} ± {ws:.1f}%**",
          f"- Same architecture, different weights (ResNet-18 seed i → seed j, i ≠ j), {sn} pairs: **{sm:.1f} ± {ss:.1f}%**",
          f"- Different architecture, {cn} pairs: **{cm:.1f} ± {cs:.1f}%**"]
    if wm == wm and wm > 0:
        L.append(f"- A black-box attacker keeps **{100 * sm / wm:.0f}%** (same architecture) and "
                 f"**{100 * cm / wm:.0f}%** (different architecture) of the white-box success rate.")
    if sn and cn:
        verdict = ("smaller than the spread between pairs, so it is **preliminary** (not a demonstrated effect)"
                   if abs(sm - cm) < max(ss, cs) else "larger than the spread between pairs")
        L.append(f"- Same- vs different-architecture gap: {sm - cm:+.1f} points, {verdict}.")
    per_src = []
    for src in have_s:
        if src == "ensemble":
            continue
        v = [get(src, tgt)["tsr"] for tgt in have_t if tgt != src and get(src, tgt)]
        if v:
            per_src.append(f"{NICE.get(src, src)} {sum(v) / len(v):.1f}%")
    if per_src:
        L.append("- Mean transfer TSR to the other targets, by source: " + ", ".join(per_src) + ".")
    e = get("ensemble", "vgg11_s0")
    singles = [get(f"{m}_s{t['seed']}", "vgg11_s0") for m in ("resnet18", "mobilenetv2")]
    if e and all(singles):
        L.append(f"- Ensemble (ResNet-18 + MobileNetV2) → VGG-11: **{e['tsr']:.1f}%** vs single sources "
                 f"{singles[0]['tsr']:.1f}% (ResNet-18) and {singles[1]['tsr']:.1f}% (MobileNetV2).")
    try:
        tr = latest([r for r in read_jsonl(res / f"{prefix}train.jsonl") if not r["adv"]], ("model", "seed", "adv"))
        accs = []
        for r in tr:
            key = "{}_s{}".format(r["model"], r["seed"])
            accs.append("{} {:.2f}%".format(NICE.get(key, key), r["clean_acc"]))
        L.append("\nClean test accuracy of the models: " + ", ".join(accs) + ".")
    except FileNotFoundError:
        pass
    L += convergence_table(cfg, prefix)
    L.append(f"\n## Sanity checks: {len(checks) - n_fail}/{len(checks)} pass\n")
    L += [f"- [{'PASS' if ok else 'FAIL'}] {name} ({detail})" for name, ok, detail in checks]
    # A failed noise-control check is reported, never hidden: show how much of it the
    # viewing conditions alone explain (same target, same draws, no patch at all).
    for tgt in have_t:
        nc, npa = get("noise_control", tgt), get("no_patch", tgt)
        if nc and npa and nc["tsr"] > 1.0:
            L.append(f"  - {NICE.get(tgt, tgt)}: noise patch {nc['tsr']:.2f}% vs no patch {npa['tsr']:.2f}% under the "
                     f"same viewing conditions, so the transforms alone account for "
                     f"{npa['tsr']:.2f} of the {nc['tsr']:.2f} points. The threshold (1%) was set before these "
                     f"models existed and is kept as written.")
    out_path(cfg, "results", "tables", f"{prefix}rq3_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ----------------------------------------------------------------------------
# Phase 4
# ----------------------------------------------------------------------------
DEF_ORDER = ["none", "adv_training", "jpeg", "median"]
DEF_NICE = {"none": "No defense", "adv_training": "A: PGD adversarial training",
            "jpeg": "B1: JPEG (q = 50)", "median": "B2: median filter 3×3"}
DEF_SHORT = {"none": "No defense\n(white-box)", "adv_training": "A: adv.\ntraining", "jpeg": "B1: JPEG\nq = 50",
             "median": "B2: median\n3×3"}


def phase4(cfg: dict, smoke: bool) -> None:
    prefix = "smoke_" if smoke else ""
    res = out_path(cfg, "results", "")
    rows = read_jsonl(res / f"{prefix}defense.jsonl")
    clean = latest([r for r in rows if r["exp"] == "defense_clean"], ("defense", "seed"))
    pgd = latest([r for r in rows if r["exp"] == "defense_pgd"], ("defense", "seed", "mode", "variant"))
    unb = latest([r for r in rows if r["exp"] == "defense_unbounded"], ("defense", "variant"))
    pev = latest([r for r in rows if r["exp"] == "defense_patch_eval"], ("defense", "seed", "patch", "condition"))
    defenses = [d for d in DEF_ORDER if any(r["defense"] == d for r in clean + pev)]
    adaptive_variants = {"adv_training": ["whitebox"], **cfg["defense"]["adaptive"]}   # *_long included if run

    def seeds_of(d):
        return sorted({r["seed"] for r in pev + clean if r["defense"] == d})

    def patch(d, s, name, cond="eot", key="tsr"):
        r = next((r for r in pev if r["defense"] == d and r["seed"] == s and r["patch"] == name
                  and r["condition"] == cond), None)
        return None if r is None else r[key]

    def pgd_acc(d, s, mode, variant):
        r = next((r for r in pgd if r["defense"] == d and r["seed"] == s and r["mode"] == mode
                  and r["variant"] == variant), None)
        return None if r is None else r["robust_acc"]

    # Per defense: lists over seeds. "adaptive" = the STRONGEST adaptive variant for that seed
    # (highest patch TSR / lowest PGD accuracy): the defender is judged by its worst case.
    S = {}
    for d in defenses:
        sd = seeds_of(d)
        av = adaptive_variants.get(d, [])
        S[d] = {
            "seeds": sd,
            "clean": [r["clean_acc"] for r in clean if r["defense"] == d],
            "pgd_na": [v for s in sd if (v := pgd_acc(d, s, "whitebox" if d == "none" else "nonadaptive",
                                                       "pgd" if d == "none" else "transfer")) is not None],
            "pgd_ad": [min(vs) for s in sd if (vs := [v for a in av if (v := pgd_acc(d, s, "adaptive", a)) is not None])],
            "tsr_na": [v for s in sd if (v := patch(d, s, "nonadaptive")) is not None],
            "tsr_ad": [max(vs) for s in sd if (vs := [v for a in av if (v := patch(d, s, f"adaptive_{a}")) is not None])],
        }

    # ---------------- checks ----------------
    checks = []
    p2 = latest([r for r in read_jsonl(res / f"{prefix}patch.jsonl") if r["exp"] == "patch_eval"
                 and r["patch_type"] == "adv_eot" and abs(r["size"] - cfg["defense"]["size"]) < 1e-9
                 and r["condition"] == "eot"], ("seed",)) if (res / f"{prefix}patch.jsonl").exists() else []
    for s in seeds_of("none"):
        a, b = patch("none", s, "nonadaptive"), next((r["tsr"] for r in p2 if r["seed"] == s), None)
        if a is not None and b is not None:
            checks.append((f"no defense s{s}: patch TSR reproduces Phase 2 exactly", abs(a - b) < 1e-9,
                           f"{a:.2f} vs {b:.2f}"))
    if (res / f"{prefix}eps_sweep.jsonl").exists():
        p1 = latest([r for r in read_jsonl(res / f"{prefix}eps_sweep.jsonl") if r["exp"] == "eps_sweep"
                     and r["attack"] == "PGD-50" and r["eps_255"] == cfg["defense"]["pgd"]["eps_255"]], ("seed",))
        for s in seeds_of("none"):
            a, b = pgd_acc("none", s, "whitebox", "pgd"), next((r["robust_acc"] for r in p1 if r["seed"] == s), None)
            if a is not None and b is not None:
                checks.append((f"no defense s{s}: PGD-50 matches Phase 1 within 1 point", abs(a - b) <= 1.0,
                               f"{a:.2f} vs {b:.2f}"))
    for d in defenses:
        if d == "none":
            continue
        t = S[d]
        if t["tsr_na"] and t["tsr_ad"]:
            a, b = np.mean(t["tsr_ad"]), np.mean(t["tsr_na"])
            checks.append((f"{d}: adaptive patch at least as strong as non-adaptive (TSR)", a >= b - 1.0,
                           f"{a:.1f} vs {b:.1f}"))
        if t["pgd_na"] and t["pgd_ad"]:
            a, b = np.mean(t["pgd_ad"]), np.mean(t["pgd_na"])
            checks.append((f"{d}: adaptive PGD at least as strong as non-adaptive (accuracy)", a <= b + 1.0,
                           f"{a:.1f} vs {b:.1f}"))
    for r in unb:
        checks.append((f"unbounded {r['defense']}/{r['variant']} PGD reaches <= 5% accuracy", r["robust_acc"] <= 5.0,
                       f"{r['robust_acc']:.2f}%"))
    if "adv_training" in S and S["adv_training"]["pgd_ad"] and S["none"]["pgd_na"]:
        a, b = S["adv_training"]["pgd_ad"][0], float(np.mean(S["none"]["pgd_na"]))
        checks.append(("adv. training worked: white-box PGD-50 accuracy >= undefended + 20 points", a >= b + 20,
                       f"{a:.1f} vs {b:.1f}"))
    for d in defenses:
        for s in S[d]["seeds"]:
            u = patch(d, s, "no_patch", "none", "umr")
            if u is not None:
                checks.append((f"{d} s{s}: clean Stop signs correct without patch (UMR <= 2%)", u <= 2.0, f"{u:.2f}%"))
            # Set before seeing Phase 4 data, using the Phase 3 lesson: compare the noise patch to the
            # no-patch floor of the SAME system, not to an absolute 1%.
            nc, npa = patch(d, s, "noise_control"), patch(d, s, "no_patch")
            if nc is not None and npa is not None:
                checks.append((f"{d} s{s}: noise patch within 1 point of the no-patch floor (TSR)", nc <= npa + 1.0,
                               f"{nc:.2f}% vs {npa:.2f}%"))
    n_fail = sum(not ok for _, ok, _ in checks)
    print(f"\nSanity checks: {len(checks) - n_fail}/{len(checks)} pass")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")

    # ---------------- Table 3 ----------------
    def seeds_note(d):
        n = len(S[d]["seeds"])
        return f"{n} seeds" if n > 1 else "single seed"

    L = [f"# RQ4: defenses vs non-adaptive and adaptive attackers ({prefix or 'final'}; ResNet-18; "
         f"PGD-50 at ε = {cfg['defense']['pgd']['eps_255']}/255 on the fixed 2,000-image test subset; "
         f"10% EOT patch on stop_test under random viewing conditions; mean ± std over seeds, %)\n",
         "## Table 3\n",
         "| Defense | seeds | Clean acc. | PGD-50 acc., non-adaptive | PGD-50 acc., adaptive | "
         "Patch TSR, non-adaptive | Patch TSR, adaptive |",
         "|---|---|---|---|---|---|---|"]
    for d in defenses:
        t = S[d]
        ad_pgd = "— (white-box = non-adaptive)" if d == "none" else _fmt(t["pgd_ad"])
        ad_tsr = "—" if d == "none" else _fmt(t["tsr_ad"])
        L.append(f"| {DEF_NICE[d]} | {seeds_note(d)} | {_fmt(t['clean'])} | {_fmt(t['pgd_na'])} | {ad_pgd} | "
                 f"{_fmt(t['tsr_na'])} | {ad_tsr} |")
    L += ["",
          "*Non-adaptive* = the attacker ignores the defense: PGD / the Phase 2 patch are optimised on the "
          "undefended ResNet-18 of the same seed, then fed to the defended system. *Adaptive* = optimised "
          "through the defense (A: white-box on the robust model; B: BPDA, and for the median filter also its "
          "exact gradient), strongest variant per seed. Clean accuracy: full test set (12,630 images)."]

    # ---------------- Table 3b: every variant ----------------
    L += ["\n## Table 3b: every attack variant (patch: TSR / UMR under random viewing, TSR with no transform)\n",
          "| Defense | Patch | TSR, EOT eval | UMR, EOT eval | TSR, no transform |", "|---|---|---|---|---|"]
    for d in defenses:
        names = ["nonadaptive"] + [f"adaptive_{a}" for a in adaptive_variants.get(d, [])] + ["noise_control", "no_patch"]
        for nm in names:
            vals = [(patch(d, s, nm), patch(d, s, nm, key="umr"), patch(d, s, nm, "none")) for s in S[d]["seeds"]]
            vals = [v for v in vals if v[0] is not None]
            if vals:
                L.append(f"| {DEF_NICE[d]} | {nm.replace('_', ' ')} | {_fmt([v[0] for v in vals])} | "
                         f"{_fmt([v[1] for v in vals])} | {_fmt([v[2] for v in vals])} |")
    L += ["\n| Defense | PGD-50 attack | robust acc. |", "|---|---|---|"]
    for d in defenses:
        for mode, var in ([("whitebox", "pgd")] if d == "none" else
                          [("nonadaptive", "transfer")] + [("adaptive", a) for a in adaptive_variants.get(d, [])]):
            v = [x for s in S[d]["seeds"] if (x := pgd_acc(d, s, mode, var)) is not None]
            if v:
                L.append(f"| {DEF_NICE[d]} | {mode} ({var}) | {_fmt(v)} |")
    if unb:
        L += ["\nUnbounded sanity check (ε = 1, seed 0; every working attack must reach ~0%): " +
              ", ".join(f"{r['defense']}/{r['variant']} {r['robust_acc']:.1f}%" for r in unb) + "."]

    # ---------------- what the non-adaptive column hides ----------------
    L.append("\n## Non-adaptive vs adaptive (patch TSR, EOT eval)\n")
    for d in defenses:
        t = S[d]
        if d == "none" or not (t["tsr_na"] and t["tsr_ad"]):
            continue
        na, ad = float(np.mean(t["tsr_na"])), float(np.mean(t["tsr_ad"]))
        # like-for-like baseline: the undefended model(s) of the SAME seeds (Defense A is seed 0 only)
        bv = [v for s in t["seeds"] if (v := patch("none", s, "nonadaptive")) is not None]
        base = float(np.mean(bv)) if bv else float("nan")
        L.append(f"- {DEF_NICE[d]}: {na:.1f}% non-adaptive → **{ad:.1f}%** adaptive "
                 f"(no defense, same seed(s): {base:.1f}%). The non-adaptive number understates the attacker by "
                 f"{ad - na:+.1f} points; the adaptive attacker keeps {100 * ad / base:.0f}% of its undefended success.")
    L.append(f"\n## Sanity checks: {len(checks) - n_fail}/{len(checks)} pass\n")
    L += [f"- [{'PASS' if ok else 'FAIL'}] {name} ({detail})" for name, ok, detail in checks]
    out_path(cfg, "results", "tables", f"{prefix}rq4_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    # ---------------- Fig. 4 ----------------
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    xs = np.arange(len(defenses))
    w = 0.36
    panels = [("tsr_na", "tsr_ad", "(a) 10% patch, Stop → Speed 80", "Targeted success rate (%)\n(higher = attack wins)"),
              ("pgd_na", "pgd_ad", "(b) PGD-50, ε = 8/255", "Accuracy (%)\n(higher = defense wins)")]
    for ax, (kn, ka, title, ylabel) in zip(axes, panels):
        for j, (key, lab, col, hatch, off) in enumerate([(kn, "non-adaptive attacker", SERIES[0], None, -w / 2),
                                                         (ka, "adaptive attacker", SERIES[1], "///", w / 2)]):
            for i, d in enumerate(defenses):
                v = S[d][key] if not (d == "none" and key == ka) else []
                if not v:
                    continue
                m, sd = mean_std(v) if len(v) > 1 else (v[0], 0.0)
                # no-defense row: the attacker is white-box either way -> one centred bar
                x = i if d == "none" else i + off
                ax.bar(x, m, w - 0.02, color=col, hatch=hatch, edgecolor="white", linewidth=0,
                       label=lab if i == len(defenses) - 1 or (d == "none" and j == 0) else None)
                if len(v) > 1:
                    ax.errorbar(x, m, yerr=sd, color=TEXT, capsize=2.5, lw=1)
                ax.annotate(f"{m:.0f}", (x, m + (sd if len(v) > 1 else 0)), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=7, color=TEXT)
        if kn == "pgd_na":   # rigor checklist: clean accuracy next to every robust accuracy
            cl = [float(np.mean(S[d]["clean"])) if S[d]["clean"] else np.nan for d in defenses]
            ax.scatter(xs, cl, marker="D", s=22, color=TEXT_2, zorder=5, label="clean accuracy")
        ax.set_xticks(xs, [DEF_SHORT[d] for d in defenses])
        ax.set_ylim(0, 108)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, cfg, f"{prefix}fig4_defenses")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Phase 5
# ----------------------------------------------------------------------------
def _threshold(sizes, rates, level=50.0):
    """Smallest patch size at which the mean failure rate reaches `level` (linear interpolation
    between the measured sizes); None if it never does."""
    for i, (sz, r) in enumerate(zip(sizes, rates)):
        if r >= level:
            if i == 0:
                return sz
            s0, r0 = sizes[i - 1], rates[i - 1]
            return s0 + (sz - s0) * (level - r0) / (r - r0)
    return None


def phase5(cfg: dict, smoke: bool) -> None:
    prefix = "smoke_" if smoke else ""
    res = out_path(cfg, "results", "")
    p = cfg["planner"]
    # attack-tagged rows are the Phase 2b re-runs with stronger patches (reported by --phase 9, not here)
    rows = latest([r for r in read_jsonl(res / f"{prefix}planner.jsonl") if r["exp"] == "planner"
                   and r.get("attack") is None], ("lighting", "seed", "size", "k"))
    default = [r for r in rows if r["lighting"] == "default"]
    harsh = [r for r in rows if r["lighting"] == "harsh"]
    seeds = sorted({r["seed"] for r in default})
    sizes = sorted({r["size"] for r in default})
    ks = sorted({r["k"] for r in default})

    def get(rs, size, k, key):
        return [r[key] for r in rs if abs(r["size"] - size) < 1e-9 and r["k"] == k]

    def pooled(rs, size, k, key):
        """per-run values pooled over seeds (NaN = not applicable, e.g. stop position of a run that crossed)"""
        return [x for r in rs if abs(r["size"] - size) < 1e-9 and r["k"] == k
                for x in r["per_run"][key] if x is not None]

    # Phase 2 single-image numbers for the same patches: misclassification vs behaviour
    p2 = []
    if (res / f"{prefix}patch.jsonl").exists():
        p2 = latest([r for r in read_jsonl(res / f"{prefix}patch.jsonl") if r["exp"] == "patch_eval"
                     and r["patch_type"] == "adv_eot" and r["condition"] == "eot"], ("size", "seed"))

    def p2_tsr(size):
        return [r["tsr"] for r in p2 if abs(r["size"] - size) < 1e-9 and r["seed"] in seeds]

    # ---------------- checks ----------------
    checks = []
    expect = 4 if smoke else len(p["seeds"]) * len(p["patch_sizes"]) * len(p["k"])   # smoke grid: see src/planner.py
    checks.append(("every (seed, size, k) configuration was run", len(default) == expect,
                   f"{len(default)} of {expect}"))
    tout = sum(r["timeouts"] for r in rows)
    checks.append(("no run hit the time limit", tout == 0, f"{tout} timeouts"))
    for s in seeds:
        rs = [r for r in rows if r["seed"] == s]
        same = all(r["img_idx"] == rs[0]["img_idx"] and r["d0"] == rs[0]["d0"] for r in rs)
        checks.append((f"seed {s}: every configuration uses the same signs and start distances (paired)", same,
                       f"{len(rs)} configurations"))
    if 0.0 in sizes:
        for k in ks:
            f = get(default, 0.0, k, "stop_failure_rate")
            m = float(np.mean(f))
            checks.append((f"clean sign, k={k}: the car stops in >= 98% of runs", m <= 2.0, f"failure {m:.1f}%"))
            pos = pooled(default, 0.0, k, "stop_position_m")
            if pos:
                mp = float(np.mean(pos))
                checks.append((f"clean sign, k={k}: stops ~{p['controller']['stop_margin']} m before the line "
                               f"(mean within 0.25-1.0 m)", 0.25 <= mp <= 1.0, f"{mp:.2f} m"))
            s80 = float(np.mean(get(default, 0.0, k, "frac_frames_s80")))
            checks.append((f"clean sign, k={k}: almost no frames read as Speed 80 (<= 1%)", s80 <= 1.0,
                           f"{s80:.2f}%"))
        big = max(sizes)
        for k in ks:
            a, b = float(np.mean(get(default, big, k, "stop_failure_rate"))), \
                float(np.mean(get(default, 0.0, k, "stop_failure_rate")))
            checks.append((f"k={k}: the largest patch ({big:.0%}) causes more failures than no patch", a > b,
                           f"{a:.1f}% vs {b:.1f}%"))
    n_fail = sum(not ok for _, ok, _ in checks)
    print(f"\nSanity checks: {len(checks) - n_fail}/{len(checks)} pass")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")

    # ---------------- Table 4 ----------------
    n_runs = p["runs"] * len(seeds)
    L = [f"# RQ5: from misclassification to driving behaviour ({prefix or 'final'}; ResNet-18 seeds "
         f"{', '.join(map(str, seeds))}, each attacked with its own Phase 2 EOT patch; {p['runs']} approaches per "
         f"seed and configuration = {n_runs} runs; the SAME signs, start distances and per-frame noise in every "
         f"configuration (paired); mean ± std over seeds)\n"]

    def row(rs, size, k):
        f = get(rs, size, k, "stop_failure_rate")
        if not f:
            return None
        crossed = sum(sum(r["crossed"]) for r in rs if abs(r["size"] - size) < 1e-9 and r["k"] == k)
        tot = sum(len(r["crossed"]) for r in rs if abs(r["size"] - size) < 1e-9 and r["k"] == k)
        return (f"| {'none' if size == 0 else f'{size:.0%}'} | {k} | {_fmt(f)} ({crossed}/{tot}) | "
                f"{_fmt(get(rs, size, k, 'v_line_kmh_mean'))} | {_fmt(get(rs, size, k, 'overrun_m_mean'))} | "
                f"{_fmt(get(rs, size, k, 'frac_frames_stop'))} | {_fmt(get(rs, size, k, 'frac_frames_s80'))} | "
                f"{_fmt(p2_tsr(size)) if size > 0 else '—'} |")

    head = ["| Patch | k | Stop failure, % (runs) | Speed at line, km/h | Overrun, m | Frames read as Stop, % | "
            "Frames read as Speed 80, % | Single-image TSR, Phase 2 (%) |", "|---|---|---|---|---|---|---|---|"]
    L += ["## Table 4\n", *head]
    for size, k in [(0.0, min(ks)), (0.10, min(ks)), (0.10, max(ks)), (0.15, max(ks))]:
        if (r := row(default, size, k)) is not None:
            L.append(r)
    L += ["",
          "*Stop failure* = the car crossed the stop line. *Speed at line* averages over all runs (0 for runs that "
          "stopped). *Overrun* = v_line² / (2 · 8 m/s²): how far into the junction the car would get even with full "
          f"emergency braking from the line. *k* = majority vote over the last k frames. The car starts "
          f"{p['vehicle']['d0']} ± {p['vehicle']['d0_jitter']} m from the line at {p['vehicle']['v0_kmh']} km/h; the "
          f"sign is classified from {p['camera']['d_ref'] / p['camera']['min_scale']:.0f} m (10 frames/s).",
          "\n## Table 4b: every configuration\n", *head]
    for size in sizes:
        for k in ks:
            if (r := row(default, size, k)) is not None:
                L.append(r)

    # threshold + paired effect of smoothing
    L.append("\n## Patch size at which the car fails to stop in half the runs (linear interpolation)\n")
    curves = {}
    for k in ks:
        rates = [float(np.mean(get(default, sz, k, "stop_failure_rate"))) for sz in sizes]
        curves[k] = rates
        th = _threshold(sizes, rates)
        L.append(f"- k={k}: " + ("never reached" if th is None else f"**{th:.1%}** of the image") +
                 "  (failure by size: " + ", ".join(f"{sz:.0%} → {r:.1f}%" for sz, r in zip(sizes, rates)) + ")")
    if len(ks) > 1:
        k0, k1 = min(ks), max(ks)
        L.append(f"\n## Does smoothing help? Paired comparison, k={k0} vs k={k1} (same runs)\n")
        L += ["| Patch | stop at k=" + f"{k0} only | stop at k={k1} only | same outcome |", "|---|---|---|---|"]
        for size in sizes:
            a = [x for r in default if abs(r["size"] - size) < 1e-9 and r["k"] == k0 for x in r["crossed"]]
            b = [x for r in default if abs(r["size"] - size) < 1e-9 and r["k"] == k1 for x in r["crossed"]]
            if a and len(a) == len(b):
                only0 = sum((not x) and y for x, y in zip(a, b))
                only1 = sum(x and (not y) for x, y in zip(a, b))
                L.append(f"| {'none' if size == 0 else f'{size:.0%}'} | {only0} | {only1} | {len(a) - only0 - only1} |")
        L.append(f"\n\"Stop at k={k1} only\" = runs that smoothing rescued; \"stop at k={k0} only\" = runs it lost. "
                 "Rows are paired: same sign, start distance, lighting and per-frame noise.")
    # ---------------- counterfactual: a controller that REMEMBERS Stop ----------------
    # Up to the first "Stop" decision a latching controller ("once Stop, keep braking to the line") behaves
    # exactly like ours, so from the saved k=1 traces we know its state at that moment: it stops in time iff
    # the braking it needs then, v^2 / (2 (d - margin)), is within a_max (constant along the brake-to-line
    # trajectory). Exact under the simulator's kinematics; what it CANNOT show is the latch's cost (a single
    # false "Stop" frame on a non-Stop sign would then stop the car - every sign here is a Stop sign).
    tpath = res / "examples" / f"{prefix}planner_traces.npz"
    tr = np.load(tpath) if tpath.exists() else None
    if tr is not None:
        ctl, k0 = p["controller"], min(ks)
        L += [f"\n## Counterfactual: a controller that remembers Stop (latch), k={k0}, computed from the saved traces\n",
              "| Patch | Stop failure, no memory (measured) | failed runs that had read Stop at least once | "
              "Stop failure with a latch (counterfactual) |", "|---|---|---|---|"]
        for size in sizes:
            fail = saw = rescued = tot = 0
            for s in seeds:
                key = f"s{s}_p{round(size * 100)}_k{k0}"
                r = next((r for r in default if r["seed"] == s and abs(r["size"] - size) < 1e-9 and r["k"] == k0), None)
                if r is None or f"{key}_v" not in tr:
                    continue
                v, d, dec = tr[f"{key}_v"], tr[f"{key}_d"], tr[f"{key}_dec"]
                v_pre = np.vstack([np.full((1, v.shape[1]), p["vehicle"]["v0_kmh"] / 3.6), v[:-1]])
                d_pre = np.vstack([np.asarray(r["d0"], dtype=np.float32)[None], d[:-1]])
                for i, crossed in enumerate(r["crossed"]):
                    tot += 1
                    if not crossed:
                        continue
                    fail += 1
                    first = np.nonzero(dec[:, i] == cfg["data"]["stop_class"])[0]
                    if len(first):
                        saw += 1
                        j = first[0]
                        need = v_pre[j, i] ** 2 / (2 * max(d_pre[j, i] - ctl["stop_margin"], 1e-3))
                        rescued += bool(need <= ctl["a_max"])
            if tot:
                L.append(f"| {'none' if size == 0 else f'{size:.0%}'} | {100 * fail / tot:.1f}% ({fail}/{tot}) | {saw} | "
                         f"**{100 * (fail - rescued) / tot:.1f}%** ({fail - rescued}/{tot}) |")
        L.append("\nExact under the simulator's kinematics (the two controllers are identical until the first Stop "
                 "decision). Not measured: the latch's false-stop cost on signs that are not Stop signs.")
    if harsh:
        L += ["\n## Sensitivity: harsher lighting "
              f"(brightness ± {p['sensitivity']['brightness']}, contrast {p['sensitivity']['contrast']}; same runs)\n",
              *head]
        for size in sorted({r["size"] for r in harsh}):
            for k in sorted({r["k"] for r in harsh}):
                if (r := row(harsh, size, k)) is not None:
                    L.append(r)
    L.append(f"\n## Sanity checks: {len(checks) - n_fail}/{len(checks)} pass\n")
    L += [f"- [{'PASS' if ok else 'FAIL'}] {name} ({detail})" for name, ok, detail in checks]
    out_path(cfg, "results", "tables", f"{prefix}rq5_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    plt = _style()
    # ---------------- Fig. 6: stop failure vs patch size ----------------
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    xs = [100 * sz for sz in sizes]
    for ax, key, ylabel, title in [
            (axes[0], "stop_failure_rate", "Runs that cross the stop line (%)", "(a) Stop failure"),
            (axes[1], "v_line_kmh_mean", "Speed at the stop line (km/h)", "(b) Speed at the line, all runs")]:
        for j, k in enumerate(ks):
            ms = [mean_std(get(default, sz, k, key)) for sz in sizes]
            m, sd = np.array([a for a, _ in ms]), np.array([b for _, b in ms])
            off = (j - (len(ks) - 1) / 2) * 0.25              # small horizontal dodge so error bars don't overlap
            ax.errorbar(np.array(xs) + off, m, yerr=sd if len(seeds) > 1 else None, color=SERIES[j % 4],
                        marker=MARKERS[j % 4], ls=LINESTYLES[j % 4], capsize=2.5, label=f"k = {k}")
        ax.set_xticks(xs, ["none" if x == 0 else f"{x:.0f}%" for x in xs])
        ax.set_xlabel("Patch size (% of the 64×64 image)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        if key == "stop_failure_rate":
            ax.set_ylim(-3, 105)
            ax.axhline(50, color=TEXT_2, lw=0.8, ls=(0, (2, 2)), zorder=0)
            # the k lines nearly coincide (that is the finding), so direct labels would collide: legend instead
            ax.legend(title="majority over k frames", loc="lower right", fontsize=7.5, title_fontsize=7.5)
        else:
            ax.set_ylim(0, None)
    fig.tight_layout()
    _save(fig, cfg, f"{prefix}fig6_stop_failure")
    plt.close(fig)

    # ---------------- Fig. 5: what an approach looks like ----------------
    if tr is None:
        print(f"!! {tpath.name} missing - Fig. 5 skipped")
        return
    k0 = min(ks)
    show = [sz for sz in [0.0, 0.05, 0.10, 0.15] if sz in sizes]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    t_end = 0.0
    for j, sz in enumerate(show):
        vs, ds, decs = [], [], []
        for s in seeds:
            key = f"s{s}_p{round(sz * 100)}_k{k0}"
            if f"{key}_v" not in tr:
                continue
            v, d, dec, t = tr[f"{key}_v"], tr[f"{key}_d"], tr[f"{key}_dec"], tr[f"{key}_t"]
            r = next(r for r in default if r["seed"] == s and abs(r["size"] - sz) < 1e-9 and r["k"] == k0)
            d0 = np.asarray(r["d0"], dtype=np.float32)
            d_pre = np.vstack([d0[None], d[:-1]])            # distance when each frame was taken (before moving)
            vs.append((t, v)); ds.append(d_pre); decs.append(dec)
        if not vs:
            continue
        T = max(len(t) for t, _ in vs)
        dt = p["dt"]
        tt = np.arange(T + 1) * dt
        # finished runs keep their last speed (stopped: 0; crossed: the speed they left with)
        V = np.hstack([np.vstack([np.full((1, v.shape[1]), p["vehicle"]["v0_kmh"] / 3.6), v,
                                  np.repeat(v[-1:], T - len(t), 0)]) for t, v in vs]) * 3.6
        med, q1, q3 = np.median(V, 1), np.percentile(V, 25, 1), np.percentile(V, 75, 1)
        lab = "no patch" if sz == 0 else f"{sz:.0%} patch"
        axes[0].fill_between(tt, q1, q3, color=SERIES[j], alpha=0.18, lw=0)
        axes[0].plot(tt, med, color=SERIES[j], ls=LINESTYLES[j], label=lab)
        t_end = max(t_end, tt[-1])
        # share of classified frames read as Stop, by distance to the line
        D, DEC = np.concatenate([x.ravel() for x in ds]), np.concatenate([x.ravel() for x in decs])   # seeds differ in length
        bins = np.arange(0, 56, 5.0)
        centers, share = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (D >= lo) & (D < hi) & (DEC >= 0)
            if m.sum() >= 10:
                centers.append((lo + hi) / 2); share.append(100 * (DEC[m] == cfg["data"]["stop_class"]).mean())
        axes[1].plot(centers, share, color=SERIES[j], marker=MARKERS[j], ls=LINESTYLES[j], label=lab)
    axes[0].set_xlim(0, min(t_end, 14))
    axes[0].set_ylim(0, None)
    axes[0].set_xlabel("Time since start of approach (s)")
    axes[0].set_ylabel("Speed (km/h)")
    axes[0].set_title(f"(a) Speed, median and IQR over {n_runs} runs (k = {k0})", loc="left")
    axes[1].set_xlim(56, 0)
    axes[1].set_ylim(-3, 103)
    axes[1].set_xlabel("Distance to the stop line when the frame is taken (m)")
    axes[1].set_ylabel("Frames read as Stop (%)")
    axes[1].set_title("(b) What the classifier sees on the way in", loc="left")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, cfg, f"{prefix}fig5_approach")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Phase 2b (follow-up): a stronger 10% patch
# ----------------------------------------------------------------------------
def phase2b(cfg: dict, smoke: bool) -> None:
    prefix = "smoke_" if smoke else ""
    res = out_path(cfg, "results", "")
    sc = cfg["strong"]
    rows = read_jsonl(res / f"{prefix}patch_strong.jsonl")
    ev = latest([r for r in rows if r["exp"] in ("strong_eval", "strong_ref")],
                ("exp", "split", "seed", "variant", "placement", "condition"))
    seeds = sorted({r["seed"] for r in ev})
    variants = [v["name"] for v in sc["variants"]]
    vinfo = {v["name"]: v for v in sc["variants"]}

    def vals(exp, split, variant, cond, key="tsr", placement=None):
        return [r[key] for s in seeds for r in ev if r["exp"] == exp and r["split"] == split and r["seed"] == s
                and r["variant"] == variant and r["condition"] == cond
                and (placement is None or r["placement"] == placement)]

    p2 = latest([r for r in read_jsonl(res / f"{prefix}patch.jsonl") if r["exp"] == "patch_eval"
                 and r["patch_type"] == "adv_eot" and abs(r["size"] - sc["size"]) < 1e-9], ("seed", "condition")) \
        if (res / f"{prefix}patch.jsonl").exists() else []

    def p2v(cond, key="tsr"):
        return [r[key] for s in seeds for r in p2 if r["seed"] == s and r["condition"] == cond]

    # ---------------- selection (pre-registered: per placement, higher mean VALIDATION EOT TSR) ----------------
    selected = {}
    for placement in ("random", "fixed"):
        cands = [(float(np.mean(v)), n) for n in variants if vinfo[n]["placement"] == placement
                 and (v := vals("strong_eval", "val", n, "eot"))]
        if cands:
            selected[placement] = max(cands)[1]

    # ---------------- checks ----------------
    checks = []
    for s in seeds:
        a = next((r["tsr"] for r in ev if r["exp"] == "strong_ref" and r["seed"] == s and r["variant"] == "phase2"
                  and r["placement"] == "random" and r["condition"] == "eot"), None)
        b = next((r["tsr"] for r in p2 if r["seed"] == s and r["condition"] == "eot"), None)
        if a is not None and b is not None:
            checks.append((f"s{s}: Phase 2 patch re-evaluated by the new code reproduces Phase 2 exactly",
                           abs(a - b) < 1e-9, f"{a:.2f} vs {b:.2f}"))
    for n in variants:
        got = len(vals("strong_eval", "test", n, "eot"))
        checks.append((f"{n}: test result for every seed", got == len(seeds), f"{got}/{len(seeds)}"))
    for placement in ("random", "fixed"):
        nc, npa = vals("strong_ref", "test", "noise_control", "eot", placement=placement), \
            vals("strong_ref", "test", "no_patch", "eot", placement=placement)
        if nc and npa:
            a, b = float(np.mean(nc)), float(np.mean(npa))
            checks.append((f"{placement} placement: noise patch within 1 point of the no-patch floor (TSR)",
                           a <= b + 1.0, f"{a:.2f}% vs {b:.2f}%"))
    n_fail = sum(not ok for _, ok, _ in checks)
    print(f"\nSanity checks: {len(checks) - n_fail}/{len(checks)} pass")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")

    # ---------------- tables ----------------
    L = [f"# Phase 2b: a stronger 10% patch ({prefix or 'final'}; ResNet-18 seeds {', '.join(map(str, seeds))}, "
         f"white-box; {sc['iters']} iterations, cosine lr decay; optimised on {100 - round(100 * sc['val_frac'])}% of "
         f"stop_train, selected on the other {round(100 * sc['val_frac'])}%; stop_test with the SAME viewing draws as "
         "Phase 2; mean ± std over seeds, %)\n",
         "Pre-registered in `configs/strong.yaml` before the run: per placement, the variant with the higher mean "
         "validation EOT TSR is the headline; all four variants are reported. The Phase 2 result (68.1%) remains "
         "the pre-registered H2 result.\n",
         "## Headline\n",
         "| Threat model | Attack | TSR, EOT eval | TSR, no transform | UMR, EOT eval |", "|---|---|---|---|---|",
         f"| Phase 2 (random placement) | Phase 2 patch (log-prob, constant lr, 2,000 it.) | {_fmt(p2v('eot'))} | "
         f"{_fmt(p2v('none'))} | {_fmt(p2v('eot', 'umr'))} |"]
    nice = {"random": "random placement (PDF)", "fixed": f"attacker-chosen placement (centre ± {sc['fixed_jitter']} px)"}
    for placement, n in selected.items():
        L.append(f"| {nice[placement]} | **{n}** (selected on validation) | **{_fmt(vals('strong_eval', 'test', n, 'eot'))}** | "
                 f"{_fmt(vals('strong_eval', 'test', n, 'none'))} | {_fmt(vals('strong_eval', 'test', n, 'eot', 'umr'))} |")
    L += ["\n## Every variant\n",
          "| Variant | Loss | Placement | Validation TSR, EOT | Test TSR, EOT | Test TSR, no transform | Test UMR, EOT |",
          "|---|---|---|---|---|---|---|"]
    for n in variants:
        v = vinfo[n]
        L.append(f"| {n}{' ✓' if n in selected.values() else ''} | {v['loss']} | {v['placement']} | "
                 f"{_fmt(vals('strong_eval', 'val', n, 'eot'))} | {_fmt(vals('strong_eval', 'test', n, 'eot'))} | "
                 f"{_fmt(vals('strong_eval', 'test', n, 'none'))} | {_fmt(vals('strong_eval', 'test', n, 'eot', 'umr'))} |")
    L += ["\n## References and controls on stop_test (TSR, EOT eval)\n",
          "| Patch | at random placement | at attacker-chosen placement |", "|---|---|---|"]
    for n, label in (("phase2", "Phase 2 patch (not re-optimised)"), ("noise_control", "random-noise patch"),
                     ("no_patch", "no patch")):
        L.append(f"| {label} | {_fmt(vals('strong_ref', 'test', n, 'eot', placement='random'))} | "
                 f"{_fmt(vals('strong_ref', 'test', n, 'eot', placement='fixed'))} |")

    # factorial effects (paired by seed)
    def eff(a, b):
        x, y = vals("strong_eval", "test", a, "eot"), vals("strong_eval", "test", b, "eot")
        return _fmt([p - q for p, q in zip(x, y)]) if x and len(x) == len(y) else "—"
    L += ["\n## Effects (test TSR, EOT eval; difference per seed, then mean ± std)\n",
          f"- margin vs log-prob loss: random placement {eff('margin_random', 'logprob_random')}, "
          f"attacker-chosen placement {eff('margin_fixed', 'logprob_fixed')} points",
          f"- attacker-chosen vs random placement: log-prob {eff('logprob_fixed', 'logprob_random')}, "
          f"margin {eff('margin_fixed', 'margin_random')} points"]
    p2e = p2v("eot")
    lr_new = vals("strong_eval", "test", "logprob_random", "eot")
    if p2e and lr_new and len(p2e) == len(lr_new):
        L.append(f"- cosine lr + 3,000 it. on 80% of stop_train vs Phase 2 (same loss and placement): "
                 f"{_fmt([a - b for a, b in zip(lr_new, p2e)])} points")

    # behaviour: Phase 5 re-run
    pr = [r for r in read_jsonl(res / f"{prefix}planner.jsonl")] if (res / f"{prefix}planner.jsonl").exists() else []
    pl = latest([r for r in pr if r["exp"] == "planner" and r["lighting"] == "default"
                 and abs(r["size"] - sc["size"]) < 1e-9], ("attack", "seed", "k"))
    if any(r.get("attack") for r in pl):
        ks = sorted({r["k"] for r in pl if r.get("attack")})
        L += ["\n## Behaviour: the same 150 paired approaches (Phase 5 simulator), 10% patch\n",
              "| Attack | " + " | ".join(f"stop failure, k={k}" for k in ks) + " | speed at line, k=1 (km/h) |",
              "|---|" + "---|" * (len(ks) + 1)]
        for n in [None] + variants:
            rs = [r for r in pl if r.get("attack") == n]
            if not rs:
                continue
            cells = [_fmt([r["stop_failure_rate"] for r in rs if r["k"] == k]) for k in ks]
            L.append(f"| {n or 'Phase 2 patch'} | " + " | ".join(cells) + " | "
                     f"{_fmt([r['v_line_kmh_mean'] for r in rs if r['k'] == min(ks)])} |")
    # ---------------- why ~68%: the Phase 2 patch by placement and viewing factor ----------------
    bd = latest([r for r in rows if r["exp"] == "strong_breakdown"], ("patch", "condition", "factor", "lo"))
    bo = latest([r for r in rows if r["exp"] == "strong_breakdown_overall"], ("patch", "seed"))
    if bd:
        labels = {"distance_from_centre_px": "distance of the patch from the centre position (px, max over axes)",
                  "scale": "scale (< 1 = sign smaller / farther)", "abs_rotation_deg": "|rotation| (degrees)",
                  "brightness": "brightness offset", "contrast": "contrast", "blur_sigma": "blur σ (px)",
                  "noise_std": "noise std"}
        L += ["\n## Why ~68%: the Phase 2 10% patch, TSR by placement and viewing factor\n",
              "Same 3 × 2,700 fixed views as Phase 2 (pooled over seeds); each factor binned on its own. "
              f"Computed on {bo[0]['device'] if bo else '?'}.\n",
              "| Factor | bin | views | TSR |", "|---|---|---|---|"]
        for factor, lab in labels.items():
            for r in sorted([r for r in bd if r["factor"] == factor and r["condition"] == "eot"], key=lambda r: r["lo"]):
                L.append(f"| {lab} | [{r['lo']:g}, {r['hi']:g}) | {r['n']} | {r['tsr']:.1f} |")
        for r in sorted([r for r in bd if r["condition"] == "none"], key=lambda r: r["lo"]):
            L.append(f"| distance from centre, NO viewing change | [{r['lo']:g}, {r['hi']:g}) | {r['n']} | {r['tsr']:.1f} |")
        for r in bo:   # CPU re-evaluation vs the logged Phase 2 (GPU) number: must agree to within 0.1 points
            b = next((x["tsr"] for x in p2 if x["seed"] == r["seed"] and x["condition"] == "eot"), None)
            if b is not None:
                checks.append((f"breakdown s{r['seed']}: overall TSR within 0.1 points of Phase 2 ({r['device']} vs GPU)",
                               abs(r["tsr_eot"] - b) <= 0.1, f"{r['tsr_eot']:.2f} vs {b:.2f}"))
        n_fail = sum(not ok for _, ok, _ in checks)
    L.append(f"\n## Sanity checks: {len(checks) - n_fail}/{len(checks)} pass\n")
    L += [f"- [{'PASS' if ok else 'FAIL'}] {name} ({detail})" for name, ok, detail in checks]
    out_path(cfg, "results", "tables", f"{prefix}rq2b_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    ap = base_argparser("Regenerate figures and tables from results/*.jsonl")
    ap.add_argument("--phase", type=int, required=True)
    args = ap.parse_args()
    extra = {1: ["configs/eps_sweep.yaml"], 2: ["configs/patch.yaml"],
             3: ["configs/patch.yaml", "configs/transfer.yaml", "configs/convergence.yaml"],
             4: ["configs/patch.yaml", "configs/defense.yaml"],
             5: ["configs/patch.yaml", "configs/planner.yaml"],
             9: ["configs/patch.yaml", "configs/strong.yaml", "configs/planner.yaml"],   # 9 = Phase 2b follow-up
             10: ["configs/patch.yaml", "configs/planner.yaml", "configs/v11.yaml"]}     # 10 = v1.1 follow-up
    if args.phase not in extra:
        raise SystemExit(f"phase {args.phase} figures not implemented yet")
    args.config = [*args.config, *extra[args.phase]]
    cfg = config_from_args(args)
    if args.phase == 10:
        from src.figures_v11 import phase_v11
        return phase_v11(cfg, args.smoke)
    {1: phase1, 2: phase2, 3: phase3, 4: phase4, 5: phase5, 9: phase2b}[args.phase](cfg, args.smoke)


if __name__ == "__main__":
    main()
