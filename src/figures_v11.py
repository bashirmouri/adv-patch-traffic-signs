"""v1.1 follow-up: tables, hypothesis verdicts (H6-H11, pre-registered in NOTES.md) and Fig. 7.

    python -m src.figures --phase 10           -> results/tables/v11_summary.md, figures/fig7_v11.pdf/.png

Reads results/v11.jsonl (+ results/planner.jsonl, results/examples/planner_traces.npz and
results/patch_strong.jsonl for the cross-checks against v1.0). Never trains or simulates anything.
"""
from __future__ import annotations

import numpy as np

from src.utils import mean_std, out_path, read_jsonl

DIST_NAME = {"shrink": "shrink (v1.0)", "crop": "detector crop"}


def _ms(vals, digits=1):
    if not vals:
        return "–"
    m, s = mean_std(vals)
    return f"{m:.{digits}f}" if len(vals) == 1 else f"{m:.{digits}f} ± {s:.{digits}f}"


def _counterfactual_crossed(r, tr, cfg):
    """v1.0 latch counterfactual for one planner row (k=1), per run: still crossed with a latch?"""
    p, ctl = cfg["planner"], cfg["planner"]["controller"]
    key = f"s{r['seed']}_p{round(r['size'] * 100)}_k{r['k']}"
    if f"{key}_v" not in tr:
        return None
    v, d, dec = tr[f"{key}_v"], tr[f"{key}_d"], tr[f"{key}_dec"]
    v_pre = np.vstack([np.full((1, v.shape[1]), p["vehicle"]["v0_kmh"] / 3.6), v[:-1]])
    d_pre = np.vstack([np.asarray(r["d0"], dtype=np.float32)[None], d[:-1]])
    out = []
    for i, crossed in enumerate(r["crossed"]):
        if not crossed:
            out.append(False)
            continue
        first = np.nonzero(dec[:, i] == cfg["data"]["stop_class"])[0]
        if not len(first):
            out.append(True)
            continue
        j = first[0]
        need = v_pre[j, i] ** 2 / (2 * max(d_pre[j, i] - ctl["stop_margin"], 1e-3))
        out.append(not bool(need <= ctl["a_max"]))
    return out


def phase_v11(cfg: dict, smoke: bool) -> None:
    from src.figures import LINESTYLES, MARKERS, SERIES, TEXT_2, _save, _style, _threshold, latest

    prefix = "smoke_" if smoke else ""
    res = out_path(cfg, "results", "")
    path = res / f"{prefix}v11.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found - run scripts/run_v11.sh first")
    rows = read_jsonl(path)
    sims = latest([r for r in rows if r["exp"] == "v11_sim"],
                  ("block", "distance_model", "controller", "model", "seed", "signs", "patch_type", "size", "k", "d_ref"))
    far_eval = latest([r for r in rows if r["exp"] == "v11_far_eval"], ("seed", "patch", "eot", "condition"))
    erase = latest([r for r in rows if r["exp"] == "v11_erase_eval"], ("seed", "model", "patch", "condition"))
    v = cfg["v11"]
    d_ref0 = cfg["planner"]["camera"]["d_ref"]
    checks, verdicts = [], []

    def sel(block, **kw):
        out = [r for r in sims if r["block"] == block]
        for key, val in kw.items():
            out = [r for r in out if (abs(r[key] - val) < 1e-9 if isinstance(val, float) else r[key] == val)]
        return out

    def fails(block, **kw):
        return [r["stop_failure_rate"] for r in sel(block, **kw)]

    def mean_or_none(vals):
        return float(np.mean(vals)) if vals else None

    sizes_all = [0.0, *v["patch_sizes"]]
    kinds = [("none", 0.0)] + [(t, s) for t in v["patch_types"] for s in v["patch_sizes"]] + [("far", v["far"]["size"])]
    seeds = sorted({r["seed"] for r in sel("main")})
    n_runs = sum(r["runs"] for r in sel("main", distance_model="shrink", controller="none", patch_type="none", k=1))

    def label(kind, size):
        return {"none": "no patch", "adv": "adversarial (Phase 2)", "grey": "grey square", "noise": "random noise",
                "far": "adversarial, resolution-adaptive"}[kind] + ("" if kind == "none" else f", {size:.0%}")

    L = ["# v1.1 follow-up: distance model, occlusion controls, Stop memory, robust model in the loop\n",
         f"Design and hypotheses H6–H11 pre-registered in NOTES.md (12 Dec 2026) before any run. Stop failure = "
         f"share of approaches that cross the stop line (mean ± std over seeds {seeds}; {n_runs} paired approaches "
         "per cell, the same as Phase 5). Patch size = share of the 64×64 image. **shrink** = v1.0 camera (the sign is "
         "drawn smaller inside the frame); **detector crop** = the sign is downsampled to its apparent size "
         f"p = 64·d_ref/d px (d_ref = {d_ref0} m; detected from p ≥ 32 px, i.e. ≤ {2 * d_ref0} m), noise added at "
         "that resolution, resized back to 64×64. **latch** = once the decision is Stop, the car keeps braking to the "
         "line (Stop memory).\n"]

    # ---------------- Table A: every patch, k = 1 ----------------
    combos = [(dm, c) for dm in v["distance_models"] for c in v["controllers"]]
    for k in v["k"]:
        L += [f"\n## {'Table 5' if k == 1 else 'Table 5, k = ' + str(k)}: stop failure (%), k = {k}\n",
              "| Patch | " + " | ".join(f"{DIST_NAME[dm]}, {'no memory' if c == 'none' else 'latch'}" for dm, c in combos)
              + " |", "|---|" + "---|" * len(combos)]
        for kind, size in kinds:
            cells = [_ms(fails("main", distance_model=dm, controller=c, patch_type=kind, size=size, k=k)) for dm, c in combos]
            if any(x != "–" for x in cells):
                L.append(f"| {label(kind, size)} | " + " | ".join(cells) + " |")

    # ---------------- thresholds ----------------
    L.append("\n## Patch size at which half the approaches fail (adversarial patch, k = 1, linear interpolation)\n")
    thr = {}
    for dm, c in combos:
        rates = [mean_or_none(fails("main", distance_model=dm, controller=c, patch_type="adv" if s else "none",
                                    size=s, k=1)) for s in sizes_all]
        if None in rates:
            continue
        thr[(dm, c)] = _threshold(sizes_all, rates)
        t = thr[(dm, c)]
        L.append(f"- {DIST_NAME[dm]}, {'no memory' if c == 'none' else 'latch'}: "
                 + ("never reached" if t is None else f"**{t:.1%}** of the image"))

    # ---------------- per-image eval of the resolution-adaptive patch ----------------
    if far_eval:
        L += ["\n## The resolution-adaptive 10% patch, per image (stop_test, 270 × 10 fixed Phase 2 draws)\n",
              "| Patch | TSR, no transform | TSR, Phase 2 EOT | TSR, Phase 2 EOT + down-up resample to 32–64 px |",
              "|---|---|---|---|"]
        for name in ("phase2", "far"):
            g = lambda e, cnd: [r["tsr"] for r in far_eval if r["patch"] == name and r["eot"] == e and r["condition"] == cnd]
            L.append(f"| {'Phase 2 patch' if name == 'phase2' else 'resolution-adaptive patch'} | "
                     f"{_ms(g('standard', 'none'))} | {_ms(g('standard', 'eot'))} | {_ms(g('with_resample', 'eot'))} |")

    # ---------------- d_ref sensitivity ----------------
    dref_rows = sel("dref")
    if dref_rows:
        drefs = sorted({r["d_ref"] for r in dref_rows} | {d_ref0})
        L += ["\n## Sensitivity to d_ref (detector crop, k = 1): stop failure (%)\n",
              "| d_ref (m) | detected from | no patch, no memory | no patch, latch | 10% adv, no memory | 10% adv, latch |",
              "|---|---|---|---|---|---|"]
        for dr in drefs:
            blk = "main" if dr == d_ref0 else "dref"
            cell = lambda kind, size, c: _ms(fails(blk, distance_model="crop", controller=c, patch_type=kind, size=size,
                                                   k=1, d_ref=dr))
            L.append(f"| {dr}{' (main)' if dr == d_ref0 else ''} | {2 * dr} m | {cell('none', 0.0, 'none')} | "
                     f"{cell('none', 0.0, 'latch')} | {cell('adv', 0.10, 'none')} | {cell('adv', 0.10, 'latch')} |")

    # ---------------- robust model ----------------
    rob = sel("robust")
    if rob:
        rk = sorted({r["k"] for r in rob})
        L += [f"\n## Adversarially trained model in the loop (seed {v['robust']['seed']}, {rob[0]['runs']} paired "
              "approaches; failure %)\n",
              "| Model | Patch | " + " | ".join(f"{DIST_NAME[dm]}, {'no mem.' if c == 'none' else 'latch'}, k={k}"
                                            for dm, c in combos for k in rk) + " |",
              "|---|---|" + "---|" * (len(combos) * len(rk))]
        for model in ("undefended", "robust"):
            for kind in ("none", "adv", "robust_adaptive"):
                cells = [_ms(fails("robust", model=model, distance_model=dm, controller=c, patch_type=kind, k=k))
                         for dm, c in combos for k in rk]
                if any(x != "–" for x in cells):
                    pname = {"none": "none", "adv": "Phase 2 patch (non-adaptive)",
                             "robust_adaptive": "robust model's adaptive patch"}[kind]
                    L.append(f"| {model} | {pname} | " + " | ".join(cells) + " |")

    # ---------------- false stops ----------------
    ns = sel("nonstop")
    if ns:
        L += ["\n## Cost of memory: approaches to clean NON-Stop signs\n",
              "False stop = the car comes to rest before the sign (pooled over seeds; 95% upper bound 3/N when 0). "
              "Any Stop = at least one k-frame decision read Stop during the approach.\n",
              "| Model | Distance model | k | runs | false stops, no memory | false stops, latch | any Stop decision |",
              "|---|---|---|---|---|---|---|"]
        for model in ("undefended", "robust"):
            for dm in v["distance_models"]:
                for k in v["k"]:
                    a = sel("nonstop", model=model, distance_model=dm, controller="none", k=k)
                    b = sel("nonstop", model=model, distance_model=dm, controller="latch", k=k)
                    if not a or not b:
                        continue
                    N = sum(len(r["stopped"]) for r in a)
                    fa = sum(sum(r["stopped"]) for r in a)
                    fb = sum(sum(r["stopped"]) for r in b)
                    anys = sum(r["any_stop_decision_rate"] * r["runs"] / 100 for r in a)
                    f = lambda x: f"{100 * x / N:.2f}% ({x}/{N})" + (f", ≤ {300 / N:.2f}%" if x == 0 else "")
                    L.append(f"| {model} | {DIST_NAME[dm]} | {k} | {N} | {f(fa)} | {f(fb)} | {100 * anys / N:.2f}% |")
        # which classes trigger the false Stop
        trig = {}
        for r in sel("nonstop", model="undefended", controller="latch", k=1):
            for s, lab in zip(r["stopped"], r["labels"]):
                if s:
                    trig[lab] = trig.get(lab, 0) + 1
        if trig:
            from src.data import short_name
            L.append("\nClasses that caused a latched false stop (undefended, k = 1, both distance models): "
                     + ", ".join(f"{short_name(c)} ({n})" for c, n in sorted(trig.items(), key=lambda x: -x[1])))

    # ---------------- optional: occlusion-augmented training ----------------
    if erase:
        tr_rows = [r for r in read_jsonl(res / f"{prefix}train.jsonl") if r.get("model") == "resnet18" and not r.get("adv")]
        clean = {m: [r["clean_acc"] for r in latest([r for r in tr_rows if bool(r.get("erase")) == (m == "erase")],
                                                     ("seed",))] for m in ("undefended", "erase")}
        g = lambda m, pt, cnd, key: [r[key] for r in erase if r["model"] == m and r["patch"] == pt and r["condition"] == cnd]
        L += ["\n## Optional: occlusion-augmented training (noise-filled rectangles, 2–15% of the image)\n",
              "| Model | clean acc. | no patch, UMR (EOT) | grey 10%, UMR (EOT) | noise 10%, UMR (EOT) | "
              "adversarial 10%, TSR (EOT) |", "|---|---|---|---|---|---|"]
        for m in ("undefended", "erase"):
            L.append(f"| {'occlusion-augmented' if m == 'erase' else 'standard (v1.0)'} | {_ms(clean[m], 2)} | "
                     f"{_ms(g(m, 'none', 'eot', 'umr'))} | {_ms(g(m, 'grey', 'eot', 'umr'))} | "
                     f"{_ms(g(m, 'noise', 'eot', 'umr'))} | {_ms(g(m, 'adv', 'eot', 'tsr'))} |")
        L.append("\nThe adversarial patch for the occlusion-augmented model is a fresh 10% EOT patch optimised against "
                 "it (white-box, same recipe as Phase 2).")

    # ---------------- hypotheses ----------------
    m = lambda **kw: mean_or_none(fails("main", **kw))
    a_crop = m(distance_model="crop", controller="none", patch_type="adv", size=0.10, k=1)
    t_crop = thr.get(("crop", "none"))
    if a_crop is not None:
        ok = a_crop >= 90 and t_crop is not None and 0.05 < t_crop <= 0.10
        verdicts.append(("H6", ok, f"crop, 10%, k=1: {a_crop:.1f}% failure; 50% threshold "
                         + ("never" if t_crop is None else f"{t_crop:.1%}")))
    ctl_vals = {(kind, dm): m(distance_model=dm, controller="none", patch_type=kind, size=0.10, k=1)
                for kind in ("grey", "noise") for dm in v["distance_models"]}
    if all(x is not None for x in ctl_vals.values()):
        verdicts.append(("H7", all(x < 10 for x in ctl_vals.values()),
                         ", ".join(f"{kind} {DIST_NAME[dm]} {x:.1f}%" for (kind, dm), x in ctl_vals.items())))
    ben = {dm: (m(distance_model=dm, controller="none", patch_type="adv", size=0.10, k=1),
                m(distance_model=dm, controller="latch", patch_type="adv", size=0.10, k=1)) for dm in v["distance_models"]}
    if all(None not in x for x in ben.values()) and "crop" in ben and "shrink" in ben:
        bc, bs = ben["crop"][0] - ben["crop"][1], ben["shrink"][0] - ben["shrink"][1]
        verdicts.append(("H8a", bc < bs, f"latch lowers 10% failure by {bc:.1f} points (crop) vs {bs:.1f} (shrink)"))
    fl = m(distance_model="crop", controller="latch", patch_type="far", size=0.10, k=1)
    if fl is not None:
        fn = m(distance_model="crop", controller="none", patch_type="far", size=0.10, k=1)
        verdicts.append(("H8b", fl >= 80, f"resolution-adaptive patch, crop, k=1: {fl:.1f}% with latch "
                         f"({fn:.1f}% without)"))
    for dm in v["distance_models"]:
        rc = mean_or_none(fails("robust", model="robust", distance_model=dm, controller="none", patch_type="none", k=1))
        uc = mean_or_none(fails("robust", model="undefended", distance_model=dm, controller="none", patch_type="none", k=1))
        ra = mean_or_none(fails("robust", model="robust", distance_model=dm, controller="none",
                                patch_type="robust_adaptive", k=1))
        if None not in (rc, uc, ra):
            verdicts.append((f"H9 ({DIST_NAME[dm]})", uc < rc <= 10 and ra >= 50,
                             f"clean failure robust {rc:.1f}% vs undefended {uc:.1f}%; adaptive patch {ra:.1f}%"))
    for dm in v["distance_models"]:
        a1 = sel("nonstop", model="undefended", distance_model=dm, controller="latch", k=1)
        a5 = sel("nonstop", model="undefended", distance_model=dm, controller="latch", k=max(v["k"]))
        if a1 and a5:
            N1 = sum(len(r["stopped"]) for r in a1)
            r1 = 100 * sum(sum(r["stopped"]) for r in a1) / N1
            r5 = 100 * sum(sum(r["stopped"]) for r in a5) / sum(len(r["stopped"]) for r in a5)
            verdicts.append((f"H10 ({DIST_NAME[dm]})", r1 < 2 and r5 <= r1,
                             f"latched false stops k=1 {r1:.2f}%, k={max(v['k'])} {r5:.2f}%"))
    if erase:
        ge = [r["umr"] for r in erase if r["model"] == "erase" and r["patch"] == "grey" and r["condition"] == "eot"]
        au = [r["tsr"] for r in erase if r["model"] == "undefended" and r["patch"] == "adv" and r["condition"] == "eot"]
        ae = [r["tsr"] for r in erase if r["model"] == "erase" and r["patch"] == "adv" and r["condition"] == "eot"]
        if ge and au and ae:
            verdicts.append(("H11", np.mean(ge) < 30 and abs(np.mean(ae) - np.mean(au)) < 10,
                             f"grey 10% UMR {np.mean(ge):.1f}%; adversarial TSR {np.mean(au):.1f}% → {np.mean(ae):.1f}%"))

    # ---------------- sanity checks (fixed in NOTES.md before the run) ----------------
    v1 = latest([r for r in read_jsonl(res / f"{prefix}planner.jsonl") if r["exp"] == "planner" and r.get("attack") is None
                 and r["lighting"] == "default"], ("seed", "size", "k"))
    n_same = n_cmp = 0
    worst = 0.0
    for r in v1:
        kind = "none" if r["size"] == 0 else "adv"
        new = sel("main", distance_model="shrink", controller="none", patch_type=kind, size=r["size"], k=r["k"],
                  seed=r["seed"])
        if new:
            n_cmp += 1
            dv = max(abs(a - b) for a, b in zip(new[0]["per_run"]["v_line_kmh"], r["per_run"]["v_line_kmh"]))
            worst = max(worst, dv)
            n_same += new[0]["crossed"] == r["crossed"] and dv < 1e-3
    checks.append(("shrink model, no memory: reproduces every v1.0 Phase 5 row (same runs cross; speed at the line "
                   "within 0.001 km/h)", n_cmp > 0 and n_same == n_cmp, f"{n_same}/{n_cmp} rows; max |Δv| {worst:.4f}"))
    tpath = res / "examples" / f"{prefix}planner_traces.npz"
    if tpath.exists():
        tr = np.load(tpath)
        n_same = n_cmp = 0
        for r in [r for r in v1 if r["k"] == 1]:
            cf = _counterfactual_crossed(r, tr, cfg)
            kind = "none" if r["size"] == 0 else "adv"
            new = sel("main", distance_model="shrink", controller="latch", patch_type=kind, size=r["size"], k=1,
                      seed=r["seed"])
            if cf is not None and new:
                n_cmp += 1
                n_same += new[0]["crossed"] == cf
        checks.append(("simulated latch (shrink, k=1) = the v1.0 counterfactual, run by run", n_cmp > 0 and n_same == n_cmp,
                       f"{n_same}/{n_cmp} rows identical"))
    viol = tot = 0
    for r in sel("main", controller="latch") + sel("robust", controller="latch"):
        twin = [x for x in sims if x["block"] == r["block"] and x["controller"] == "none" and all(
            x[k_] == r[k_] for k_ in ("distance_model", "model", "seed", "patch_type", "size", "k", "d_ref"))]
        if twin:
            tot += 1
            viol += any(a and not b for a, b in zip(r["crossed"], twin[0]["crossed"]))
    checks.append(("on Stop signs the latch never makes a run fail that the no-memory controller stops", tot > 0 and viol == 0,
                   f"{tot - viol}/{tot} paired rows"))
    cc = fails("main", distance_model="crop", controller="none", patch_type="none", k=1)
    if cc:
        checks.append(("clean car stops in >= 98% of approaches under the crop model (k=1)", np.mean(cc) <= 2.0,
                       f"failure {np.mean(cc):.1f}%"))
    if far_eval:
        ref = latest([r for r in read_jsonl(res / f"{prefix}patch_strong.jsonl") if r["exp"] == "strong_ref"
                      and r["variant"] == "phase2" and r["placement"] == "random" and r["condition"] == "eot"], ("seed",))
        for r in ref:
            mine = [x["tsr"] for x in far_eval if x["seed"] == r["seed"] and x["patch"] == "phase2"
                    and x["eot"] == "standard" and x["condition"] == "eot"]
            if mine:
                checks.append((f"s{r['seed']}: Phase 2 patch, standard EOT, reproduces Phase 2 exactly",
                               abs(mine[0] - r["tsr"]) < 1e-9, f"{mine[0]:.2f} vs {r['tsr']:.2f}"))
        checks.append(("resolution-adaptive patch evaluated for every seed",
                       {r["seed"] for r in far_eval if r["patch"] == "far"} >= set(seeds), ""))
    if ns:
        bad = [r for r in ns if cfg["data"]["stop_class"] in r["labels"]]
        checks.append(("non-Stop approaches contain no Stop sign", not bad, f"{len(ns)} rows"))

    L.append("\n## Hypotheses (pre-registered)\n")
    L += [f"- **{h}: {'holds' if ok else 'refuted'}** ({detail})" for h, ok, detail in verdicts]
    n_fail = sum(not ok for _, ok, _ in checks)
    L.append(f"\n## Sanity checks: {len(checks) - n_fail}/{len(checks)} pass\n")
    L += [f"- [{'PASS' if ok else 'FAIL'}] {name} ({detail})" for name, ok, detail in checks]
    out_path(cfg, "results", "tables", f"{prefix}v11_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    # ---------------- Fig. 7 ----------------
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    xs = [100 * s for s in sizes_all]
    series = [("adv", "shrink", "adversarial, shrink (v1.0)"), ("adv", "crop", "adversarial, detector crop"),
              ("grey", "crop", "grey square, detector crop"), ("noise", "crop", "random noise, detector crop")]
    for j, (kind, dm, lab) in enumerate(series):
        ms_ = [fails("main", distance_model=dm, controller="none", patch_type=kind if s else "none", size=s, k=1)
               for s in sizes_all]
        if any(not x for x in ms_):
            continue
        mm = np.array([np.mean(x) for x in ms_])
        sd = np.array([np.std(x, ddof=1) if len(x) > 1 else 0 for x in ms_])
        off = (j - 1.5) * 0.2
        ax.errorbar(np.array(xs) + off, mm, yerr=sd, color=SERIES[j], marker=MARKERS[j], ls=LINESTYLES[j], capsize=2.5,
                    label=lab)
    ax.set_xticks(xs, ["none" if x == 0 else f"{x:.0f}%" for x in xs])
    ax.set_xlabel("Patch size (% of the 64×64 image)")
    ax.set_ylabel("Runs that cross the stop line (%)")
    ax.set_ylim(-3, 105)
    ax.axhline(50, color=TEXT_2, lw=0.8, ls=(0, (2, 2)), zorder=0)
    ax.set_title("(a) Adversarial pattern vs occlusion (k = 1, no memory)", loc="left")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    groups = [("adv", "shrink", "Phase 2 patch,\nshrink"), ("adv", "crop", "Phase 2 patch,\ndetector crop"),
              ("far", "crop", "resolution-\nadaptive patch,\ndetector crop")]
    x = np.arange(len(groups))
    for j, (c, lab, hatch) in enumerate((("none", "no memory", None), ("latch", "Stop memory (latch)", "///"))):
        vals = [fails("main", distance_model=dm, controller=c, patch_type=kind, size=0.10, k=1) for kind, dm, _ in groups]
        mm = [np.mean(v_) if v_ else np.nan for v_ in vals]
        sd = [np.std(v_, ddof=1) if len(v_) > 1 else 0 for v_ in vals]
        bars = ax.bar(x + (j - 0.5) * 0.38, mm, 0.38, yerr=sd, capsize=2.5, color="white" if hatch else SERIES[0],
                      edgecolor=SERIES[0], hatch=hatch, label=lab, lw=1.2)
        for b_, val in zip(bars, mm):
            if not np.isnan(val):
                ax.annotate(f"{val:.0f}", (b_.get_x() + b_.get_width() / 2, val), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(x, [g[2] for g in groups], fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Runs that cross the stop line (%)")
    ax.set_title("(b) Stop memory vs an adaptive attacker (10%, k = 1)", loc="left")
    ax.legend(loc="lower left", fontsize=7)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, cfg, f"{prefix}fig7_v11")
    plt.close(fig)
