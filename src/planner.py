"""Phase 5 / RQ5: does a patch that fools the classifier make the CAR run the Stop sign?

    python -m src.planner --config configs/patch.yaml configs/planner.yaml [--smoke]

A kinematic approach simulator (position + speed only, no vehicle dynamics):

  * The car starts d0 ~ 60 +- 3 m before the stop line at 50 km/h. Every dt = 0.1 s the
    camera produces one frame.
  * Camera: one held-out Stop sign (stop_test), with the 10% (or 2/5/15%) Phase 2 patch stuck at
    a fixed place on it, is shown at apparent scale  s(d) = min(1, d_ref / d)  - small when far,
    filling the frame (like a dataset crop) once d <= d_ref. The detector only reports the sign
    once s >= min_scale, and the sign leaves the view at d < d_blind. Each run has its own
    lighting; each frame adds mild rotation / brightness jitter, blur and sensor noise.
  * Classifier: the Phase 1 ResNet-18 of the same seed as the patch (white-box attacker).
  * Controller (rule-based, decides on the MAJORITY label of the last k frames):
        Stop          -> brake to rest just before the line:  a = -v^2 / (2 (d - margin)),  |a| <= a_max
        Speed limit X -> track X km/h  (a = (X - v)/tau, clipped to [-a_dec, a_acc])
        anything else -> keep the current speed (a = 0)
    No memory beyond the k frames ("I saw Stop earlier" is NOT remembered, as the PDF specifies).
    With no new frame (sign not yet detected / out of view) the last command is held.
  * Metrics per run: did it stop before the line; speed when crossing the line; overrun =
    v_line^2 / (2 a_emergency) = how far into the junction it ends up even with full emergency
    braking starting at the line.

All runs of one configuration are simulated together as a batch (vectorised in time-lockstep).
Per-run randomness (sign, start distance, patch location, lighting) and per-frame randomness are
seeded independently of the patch size and k, so every configuration sees the SAME 150
approaches - comparisons between configurations are paired.

Results: results/planner.jsonl (one row per seed x size x k, with per-run arrays),
results/examples/planner_traces.npz (per-frame speed/distance/decision for Fig. 5).
"""
from __future__ import annotations

import time

import itertools

import numpy as np
import torch
import torch.nn.functional as F

from src.attacks import apply_patch, fixed_locations, patch_side, sample_locations
from src.data import class_subset, load_split, to_float
from src.eot import EOT
from src.models import load_model
from src.patch import control_patch, patch_file
from src.train import checkpoint_name
from src.utils import ResultsLogger, base_argparser, config_from_args, get_device, out_path

STOP = 14
# GTSRB speed-limit classes -> km/h (class 6 is "end of speed limit 80": not a limit, treated as "other")
SPEED_KMH = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}
KEEP, BRAKE, TRACK = 0, 1, 2


def majority(hist: torch.Tensor, num_classes: int = 43) -> torch.Tensor:
    """Majority label per row of hist [R, k] (-1 = empty slot, ignored; column k-1 = newest frame).
    Ties go to the most recent of the tied labels. Rows with no labels at all return -1."""
    R, k = hist.shape
    valid = hist >= 0
    onehot = torch.zeros(R, k, num_classes, device=hist.device)
    onehot.scatter_(2, hist.clamp_min(0).unsqueeze(2), 1.0)
    w = (1.0 + 1e-3 * torch.arange(k, device=hist.device, dtype=torch.float32)) * valid  # recency tie-break
    score = (onehot * w.unsqueeze(2)).sum(1)
    lab = score.argmax(1)
    return torch.where(valid.any(1), lab, torch.full_like(lab, -1))


def command_from_label(lab: torch.Tensor):
    """label -> (command kind, target speed m/s)."""
    kind = torch.full_like(lab, KEEP)
    target = torch.zeros(lab.shape, dtype=torch.float32, device=lab.device)
    kind[lab == STOP] = BRAKE
    for c, kmh in SPEED_KMH.items():
        m = lab == c
        kind[m] = TRACK
        target[m] = kmh / 3.6
    return kind, target


def acceleration(kind, target, v, d, ctl) -> torch.Tensor:
    room = (d - ctl["stop_margin"]).clamp_min(1e-3)
    a_brake = -torch.minimum(v ** 2 / (2 * room), torch.full_like(v, ctl["a_max"]))
    a_brake = torch.where(d - ctl["stop_margin"] <= 0, torch.full_like(v, -ctl["a_max"]), a_brake)
    a_track = ((target - v) / ctl["tau"]).clamp(-ctl["a_dec"], ctl["a_acc"])
    return torch.where(kind == BRAKE, a_brake, torch.where(kind == TRACK, a_track, torch.zeros_like(v)))


def crop_frames(frames: torch.Tensor, px: torch.Tensor, nz: torch.Tensor) -> torch.Tensor:
    """Detector-crop camera: image i is downsampled to px[i] x px[i] (area averaging), sensor noise nz[i]
    (drawn at full size; its top-left px x px block is used) is added at that resolution, and the result
    is resized back to the classifier's input size (bilinear). px >= input size: noise only."""
    H = frames.shape[-1]
    out = torch.empty_like(frames)
    for r in torch.unique(px).tolist():
        m = px == r
        if r >= H:
            out[m] = (frames[m] + nz[m]).clamp(0, 1)
            continue
        low = (F.interpolate(frames[m], size=(r, r), mode="area") + nz[m][..., :r, :r]).clamp(0, 1)
        out[m] = F.interpolate(low, size=(H, H), mode="bilinear", align_corners=False).clamp(0, 1)
    return out


@torch.no_grad()
def simulate(model, signs: torch.Tensor, d0: torch.Tensor, light_b: torch.Tensor, light_c: torch.Tensor,
             cfg: dict, k: int, frame_seed: int, device, record: bool = False, latch: bool = False) -> dict:
    """Simulate R approaches at once.

    signs   [R,3,64,64] float in [0,1]: the sign each run approaches, patch ALREADY applied
    d0      [R] start distance (m); light_b/light_c [R]: per-run brightness offset / contrast
    latch   v1.1: once the k-frame decision is Stop, keep braking to the line for the rest of the run
            ("Stop memory"). False = the v1.0 controller, unchanged.
    Distance model (cfg planner.camera.model, v1.1):
      'shrink' (v1.0, default): the sign is drawn at scale s = min(1, d_ref/d) INSIDE the 64x64 frame
      'crop'   : a detector crop. The whole image is downsampled to p = round(64 s) px (area averaging),
                 sensor noise is added at p x p, and it is resized back to 64x64 (bilinear) for the
                 classifier. Same detection gate (s >= min_scale) and the same random draws as 'shrink'.
    Returns per-run tensors (CPU) and, if record, per-frame traces [T, R].
    """
    p, cam, ctl, rd = cfg["planner"], cfg["planner"]["camera"], cfg["planner"]["controller"], cfg["planner"]["render"]
    dist_model = cam.get("model", "shrink")
    assert dist_model in ("shrink", "crop"), dist_model
    R, dt = len(signs), p["dt"]
    eot = EOT(image_size=signs.shape[-1])
    signs, d0, light_b, light_c = signs.to(device), d0.to(device), light_b.to(device), light_c.to(device)
    d = d0.clone()
    v = torch.full((R,), p["vehicle"]["v0_kmh"] / 3.6, device=device)
    hist = torch.full((R, k), -1, dtype=torch.long, device=device)
    kind = torch.full((R,), KEEP, dtype=torch.long, device=device)
    target = torch.zeros(R, device=device)
    alive = torch.ones(R, dtype=torch.bool, device=device)
    stopped = torch.zeros_like(alive)
    crossed = torch.zeros_like(alive)
    v_line = torch.zeros(R, device=device)
    first_stop_d = torch.full((R,), float("nan"), device=device)   # distance of the first "Stop" decision
    first_stop_v = torch.full((R,), float("nan"), device=device)   # speed at that moment
    latched = torch.zeros_like(alive)
    n_frames = torch.zeros(R, device=device)
    n_stop = torch.zeros(R, device=device)
    n_s80 = torch.zeros(R, device=device)
    tr = {"t": [], "d": [], "v": [], "decision": [], "alive": []}

    for step in range(int(p["t_max"] / dt)):
        # ---------------- perception (only for runs whose sign is visible and detected) ----------
        scale = (cam["d_ref"] / d.clamp_min(1e-3)).clamp(max=1.0)
        see = alive & (d >= cam["d_blind"]) & (scale >= cam["min_scale"])
        # per-frame randomness for ALL runs, from a generator seeded by (frame_seed, step) only
        g = torch.Generator().manual_seed(frame_seed * 1000 + step)
        U = lambda lo, hi: lo + (hi - lo) * torch.rand(R, generator=g)
        angle = U(-rd["jitter_rotation_deg"], rd["jitter_rotation_deg"])
        jb = U(-rd["jitter_brightness"], rd["jitter_brightness"])
        sigma = U(*rd["blur_sigma"])
        nstd = U(0.0, rd["noise_std"])
        noise = torch.randn(R, *signs.shape[1:], generator=g)
        decision = torch.full((R,), -1, dtype=torch.long, device=device)
        if see.any():
            idx = see.nonzero().squeeze(1)
            ic = idx.cpu()
            n = len(idx)
            prm = eot.identity(n, device)
            prm["angle"], prm["scale"] = angle[ic].to(device), scale[idx]
            prm["brightness"] = light_b[idx] + jb[ic].to(device)
            prm["contrast"], prm["sigma"] = light_c[idx], sigma[ic].to(device)
            nz = noise[ic].to(device) * nstd[ic].to(device).view(n, 1, 1, 1)
            if dist_model == "shrink":
                frames = eot(signs[idx], prm)                               # geometry, lighting, blur
                frames = (frames + nz).clamp(0, 1)
            else:
                prm["scale"] = torch.ones(n, device=device)                 # the crop is tight on the sign
                frames = crop_frames(eot(signs[idx], prm), (scale[idx] * signs.shape[-1]).round().long(), nz)
            lab = model(frames).argmax(1)
            hist[idx] = torch.cat([hist[idx, 1:], lab.unsqueeze(1)], 1)
            dec = majority(hist[idx])
            decision[idx] = dec
            kd, tg = command_from_label(dec)
            kind[idx], target[idx] = kd, tg
            n_frames[idx] += 1
            n_stop[idx] += (lab == STOP).float()
            n_s80[idx] += (lab == 5).float()
            newly = (dec == STOP) & torch.isnan(first_stop_d[idx])
            first_stop_d[idx[newly]] = d[idx[newly]]
            first_stop_v[idx[newly]] = v[idx[newly]]
            latched[idx] |= dec == STOP
        if latch:
            kind = torch.where(latched, torch.full_like(kind, BRAKE), kind)
        # ---------------- control + kinematics ----------------
        a = acceleration(kind, target, v, d, ctl)
        v_new = (v + a * dt).clamp_min(0.0)
        # if the car would reach v = 0 inside the step, it travels only until then
        t_move = torch.where((a < 0) & (v_new == 0), (v / (-a).clamp_min(1e-9)).clamp(max=dt), torch.full_like(v, dt))
        dist = v * t_move + 0.5 * a * t_move ** 2
        d_new = d - torch.where(alive, dist, torch.zeros_like(dist))
        cross_now = alive & ~crossed & (d_new < 0)
        # speed exactly at the line (constant acceleration within the step): v_line^2 = v^2 + 2 a d
        v_line = torch.where(cross_now, (v ** 2 + 2 * a * d).clamp_min(0).sqrt(), v_line)
        crossed |= cross_now
        stop_now = alive & (v_new == 0)
        stopped |= stop_now
        v = torch.where(alive, v_new, v)
        d = d_new
        alive &= ~stop_now & ~(d < -p["vehicle"]["after_line"])
        if record:
            tr["t"].append((step + 1) * dt); tr["d"].append(d.cpu()); tr["v"].append(v.cpu())
            tr["decision"].append(decision.cpu()); tr["alive"].append(alive.cpu())
        if not alive.any():
            break

    out = {
        "stopped_before_line": (stopped & ~crossed).cpu(),
        "crossed": crossed.cpu(),
        "timeout": alive.cpu(),
        "v_line_kmh": (v_line * 3.6).cpu(),
        "overrun_m": (v_line ** 2 / (2 * p["a_emergency"])).cpu(),
        "stop_position_m": torch.where(stopped & ~crossed, d, torch.full_like(d, float("nan"))).cpu(),
        "first_stop_decision_m": first_stop_d.cpu(),
        "first_stop_v_kmh": (first_stop_v * 3.6).cpu(),
        "frac_frames_stop": (n_stop / n_frames.clamp_min(1)).cpu(),
        "frac_frames_s80": (n_s80 / n_frames.clamp_min(1)).cpu(),
    }
    if record:
        out["trace"] = {key: torch.stack(val) if key != "t" else torch.tensor(val) for key, val in tr.items()}
    return out


# ----------------------------------------------------------------------------
# v1.1 follow-up (design pre-registered in NOTES.md, 12 Dec 2026; configs/v11.yaml)
# ----------------------------------------------------------------------------
def make_scenario(p: dict, xs: torch.Tensor, R: int, gseed: int) -> dict:
    """The per-run scenario, drawn exactly as in main() (v1.0): same generator, same order of draws."""
    g = torch.Generator().manual_seed(gseed)
    img_idx = torch.randint(0, len(xs), (R,), generator=g)
    d0 = p["vehicle"]["d0"] + (2 * torch.rand(R, generator=g) - 1) * p["vehicle"]["d0_jitter"]
    u_b, u_c = torch.rand(R, generator=g), torch.rand(R, generator=g)
    loc_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=g))
    r = p["render"]
    lo, hi = r["contrast"]
    return {"img_idx": img_idx, "d0": d0, "light_b": (2 * u_b - 1) * r["brightness"],
            "light_c": lo + (hi - lo) * u_c, "loc_seed": loc_seed, "clean": to_float(xs[img_idx])}


def run_v11(cfg: dict, smoke: bool, device) -> None:
    """Blocks (all rows -> results/v11.jsonl, exp='v11_sim', tagged by block):
      main    undefended ResNet-18 s0-2, 50 runs: no patch + {adv, grey, noise} x sizes (+ the resolution-
              adaptive 'far' 10% patch), x distance model x controller (none / latch) x k
      dref    crop model, d_ref sensitivity: no patch and the 10% adversarial patch, k = 1
      robust  seed 0, 150 runs: undefended vs adversarially trained model x {none, adv (Phase 2), robust's
              adaptive patch}, x distance model x controller x k
      nonstop clean NON-Stop signs (cost of memory): 500 runs per seed, undefended s0-2 and the robust model
    """
    p, v = cfg["planner"], cfg["v11"]
    H = cfg["data"]["image_size"]
    if smoke:
        v = {**v, "seeds": [0], "runs": 4, "patch_sizes": [0.10], "k": [1, 3], "d_ref_sensitivity": [20],
             "robust": {**v["robust"], "runs": 4, "k": [1]}, "nonstop": {**v["nonstop"], "runs": 6}}
    logger = ResultsLogger(out_path(cfg, "results", ("smoke_" if smoke else "") + "v11.jsonl"), cfg)
    xte, yte = load_split(cfg, "test")
    xs, _ = class_subset(xte, yte, cfg["data"]["stop_class"])
    non = yte != cfg["data"]["stop_class"]
    xn, yn = xte[non], yte[non]
    traces = {}

    def model_for(name, seed):
        ck = out_path(cfg, "checkpoints", checkpoint_name("resnet18", seed, name == "robust", smoke))
        if not ck.exists():
            print(f"!! missing {ck.name}, skipping")
            return None
        return load_model("resnet18", cfg, ck, device)

    def patch_for(kind, size, seed):
        side = patch_side(size, H)
        if kind in ("grey", "noise"):
            return control_patch(kind, side, seed, "cpu")
        f = {"adv": patch_file(cfg, size, seed, True, smoke),
             "far": patch_file(cfg, size, seed, True, smoke, suffix="_far"),
             "robust_adaptive": patch_file(cfg, size, seed, True, smoke, prefix=v["robust"]["adaptive_prefix"])}[kind]
        if not f.exists():
            print(f"!! missing {f.name}, skipping")
            return None
        return torch.load(f, map_location="cpu")["patch"].float()

    def signs_for(sc, kind, size, seed):
        if kind == "none":
            return sc["clean"]
        patch = patch_for(kind, size, seed)
        if patch is None:
            return None
        side = patch_side(size, H)
        lg = torch.Generator().manual_seed(sc["loc_seed"] + side)      # same sticker spot as v1.0 / every type
        loc = sample_locations(len(sc["clean"]), side, H, cfg["patch"]["central_frac"], lg)
        return apply_patch(sc["clean"], patch, loc)

    def sim(block, model, model_name, seed, sc, signs, kind, size, dist, ctrl, k, frame_seed, d_ref=None,
            record_key=None, labels=None):
        cam = {**p["camera"], "model": dist, **({"d_ref": d_ref} if d_ref is not None else {})}
        run_cfg = {**cfg, "planner": {**p, "camera": cam}}
        tic = time.time()
        res = simulate(model, signs, sc["d0"], sc["light_b"], sc["light_c"], run_cfg, k, frame_seed, device,
                       record=record_key is not None, latch=ctrl == "latch")
        any_stop = ~torch.isnan(res["first_stop_decision_m"])
        stopped = res["stopped_before_line"]
        nan2none = lambda t: [None if np.isnan(x) else round(float(x), 4) for x in t.tolist()]
        row = dict(exp="v11_sim", block=block, distance_model=dist, controller=ctrl, model=model_name, seed=seed,
                   signs="stop" if labels is None else "nonstop", patch_type=kind, size=size, k=k,
                   d_ref=cam["d_ref"], runs=len(signs),
                   stop_failure_rate=res["crossed"].float().mean().item() * 100,
                   stopped_rate=stopped.float().mean().item() * 100,
                   any_stop_decision_rate=any_stop.float().mean().item() * 100,
                   timeouts=int(res["timeout"].sum()),
                   v_line_kmh_mean=res["v_line_kmh"].mean().item(),
                   overrun_m_mean=res["overrun_m"].mean().item(),
                   frac_frames_stop=res["frac_frames_stop"].mean().item() * 100,
                   frac_frames_s80=res["frac_frames_s80"].mean().item() * 100,
                   crossed=[bool(x) for x in res["crossed"].tolist()],
                   stopped=[bool(x) for x in stopped.tolist()],
                   per_run={key: nan2none(res[key]) for key in
                            ("v_line_kmh", "overrun_m", "first_stop_decision_m", "first_stop_v_kmh",
                             "frac_frames_stop", "frac_frames_s80")},
                   img_idx=sc["img_idx"].tolist(), sec=round(time.time() - tic, 1))
        if labels is not None:
            row["labels"] = labels.tolist()
        logger.log(**row)
        print(f"[v11 {block:7s}] {dist:6s} {ctrl:5s} {model_name:10s} s{seed} {kind:15s} {size:4.0%} k={k} "
              f"d_ref={cam['d_ref']}: failure {row['stop_failure_rate']:5.1f}%  stopped {row['stopped_rate']:5.1f}%  "
              f"any-Stop {row['any_stop_decision_rate']:5.1f}%  v_line {row['v_line_kmh_mean']:5.1f}  "
              f"({row['sec']:.0f}s)")
        if record_key is not None:
            tr = res["trace"]
            for name, arr, dt_ in (("v", tr["v"], np.float32), ("d", tr["d"], np.float32),
                                   ("dec", tr["decision"], np.int16), ("t", tr["t"], np.float32)):
                traces[f"{record_key}_{name}"] = arr.numpy().astype(dt_)

    base = p["base_seed"]
    kinds = [("none", 0.0)] + [(t, s) for t in v["patch_types"] for s in v["patch_sizes"]] + [("far", v["far"]["size"])]
    # ---- main + dref: undefended models, the v1.0 approaches (same scenario and frame seeds -> paired) ----
    for seed in v["seeds"]:
        model = model_for("undefended", seed)
        if model is None:
            continue
        sc = make_scenario(p, xs, v["runs"], base + 1000 * seed)
        fs = base + 1000 * seed + 7
        for kind, size in kinds:
            signs = signs_for(sc, kind, size, seed)
            if signs is None:
                continue
            for dist, ctrl, k in itertools.product(v["distance_models"], v["controllers"], v["k"]):
                rk = f"s{seed}_{kind}{round(size * 100)}" if (dist == "crop" and ctrl == "none" and k == 1) else None
                sim("main", model, "undefended", seed, sc, signs, kind, size, dist, ctrl, k, fs, record_key=rk)
            if (kind, size) in (("none", 0.0), ("adv", 0.10)):
                for dref, ctrl in itertools.product(v["d_ref_sensitivity"], v["controllers"]):
                    sim("dref", model, "undefended", seed, sc, signs, kind, size, "crop", ctrl, 1, fs, d_ref=dref)
    # ---- robust: adversarially trained model vs undefended, same 150 approaches ----
    rb = v["robust"]
    s0 = rb["seed"]
    sc = make_scenario(p, xs, rb["runs"], base + 1000 * s0 + 300)
    fs = base + 1000 * s0 + 307
    for model_name in ("undefended", "robust"):
        model = model_for(model_name, s0)
        if model is None:
            continue
        for kind, size in (("none", 0.0), ("adv", 0.10), ("robust_adaptive", 0.10)):
            signs = signs_for(sc, kind, size, s0)
            if signs is None:
                continue
            for dist, ctrl, k in itertools.product(v["distance_models"], v["controllers"], rb["k"]):
                sim("robust", model, model_name, s0, sc, signs, kind, size, dist, ctrl, k, fs)
    # ---- nonstop: the cost of memory (false stops on clean non-Stop signs) ----
    ns = v["nonstop"]
    for seed in v["seeds"]:
        sc = make_scenario(p, xn, ns["runs"], base + 1000 * seed + 500)
        fs = base + 1000 * seed + 507
        labels = yn[sc["img_idx"]]
        for model_name in ("undefended", "robust"):
            if model_name == "robust" and seed != s0:
                continue
            model = model_for(model_name, seed)
            if model is None:
                continue
            for dist, ctrl, k in itertools.product(v["distance_models"], v["controllers"], v["k"]):
                sim("nonstop", model, model_name, seed, sc, sc["clean"], "none", 0.0, dist, ctrl, k, fs,
                    labels=labels)
    if traces:
        path = out_path(cfg, "results", "examples", ("smoke_" if smoke else "") + "v11_traces.npz")
        np.savez_compressed(path, **traces)
        print(f"saved traces to {path}")


def main() -> None:
    ap = base_argparser("Phase 5: approach simulator")
    ap.add_argument("--strong", action="store_true",
                    help="Phase 2b: re-run the 10%% approaches with every stronger patch in configs/strong.yaml "
                         "(rows tagged attack=<variant>; the saved traces are not touched)")
    ap.add_argument("--v11", action="store_true",
                    help="v1.1 follow-up (configs/v11.yaml): detector-crop distance model, occlusion controls, "
                         "latching controller, robust model, false stops -> results/v11.jsonl")
    args = ap.parse_args()
    cfg = config_from_args(args)
    p, smoke = cfg["planner"], args.smoke
    device = get_device()
    if args.v11:
        run_v11(cfg, smoke, device)
        return
    if smoke:
        p.update(seeds=[0], runs=4, patch_sizes=[0.0, 0.10], k=[1, 3])
    logger = ResultsLogger(out_path(cfg, "results", ("smoke_" if smoke else "") + "planner.jsonl"), cfg)
    xte, yte = load_split(cfg, "test")
    xs, _ = class_subset(xte, yte, cfg["data"]["stop_class"])            # the 270 held-out Stop signs
    traces = {}
    if args.strong:
        p["traces"] = False                      # keep planner_traces.npz = the Phase 5 traces
    for seed in p["seeds"]:
        ckpt = out_path(cfg, "checkpoints", checkpoint_name("resnet18", seed, False, smoke))
        if not ckpt.exists():
            print(f"!! missing {ckpt.name}, skipping seed {seed}")
            continue
        model = load_model("resnet18", cfg, ckpt, device)
        # ---- per-run scenario: same for every size and k (paired) ----
        R = p["runs"]
        g = torch.Generator().manual_seed(p["base_seed"] + 1000 * seed)
        img_idx = torch.randint(0, len(xs), (R,), generator=g)
        d0 = p["vehicle"]["d0"] + (2 * torch.rand(R, generator=g) - 1) * p["vehicle"]["d0_jitter"]
        u_b, u_c = torch.rand(R, generator=g), torch.rand(R, generator=g)   # lighting draws, rescaled per setting
        loc_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=g))
        clean = to_float(xs[img_idx])

        def lighting(r):
            lo, hi = r["contrast"]
            return (2 * u_b - 1) * r["brightness"], lo + (hi - lo) * u_c

        if args.strong:      # (lighting, render, size, k, keep trace, Phase 2b variant)
            sc = cfg["strong"]
            grid = [("default", p["render"], sc["size"], k_, False, v) for v in sc["variants"] for k_ in sc["planner_k"]]
        else:
            grid = [("default", p["render"], s_, k_, True, None) for s_ in p["patch_sizes"] for k_ in p["k"]]
            if p.get("sensitivity") and not smoke:
                sv = p["sensitivity"]
                grid += [("harsh", {**p["render"], **sv}, s_, k_, False, None)
                         for s_ in sv["patch_sizes"] for k_ in sv["k"]]
        signs_cache = {}
        for lighting_name, render, size, k, keep_trace, variant in grid:
            key = (size, variant["name"] if variant else None)
            if key not in signs_cache:
                if size > 0:
                    f = patch_file(cfg, size, seed, True, smoke, suffix=f"_strong_{variant['name']}" if variant else "")
                    if not f.exists():
                        print(f"!! missing {f.name}, skipping")
                        continue
                    side = patch_side(size, cfg["data"]["image_size"])
                    patch = torch.load(f)["patch"]
                    # where the sticker sits on each run's sign: fixed for the whole approach
                    lg = torch.Generator().manual_seed(loc_seed + side)
                    if variant and variant["placement"] == "fixed":
                        loc = fixed_locations(R, side, cfg["data"]["image_size"], cfg["strong"]["fixed_jitter"], lg)
                    else:
                        loc = sample_locations(R, side, cfg["data"]["image_size"], cfg["patch"]["central_frac"], lg)
                    signs_cache[key] = apply_patch(clean, patch, loc)
                else:
                    signs_cache[key] = clean
            signs = signs_cache[key]
            light_b, light_c = lighting(render)
            run_cfg = {**cfg, "planner": {**p, "render": render}}
            record = p["traces"] and keep_trace
            tic = time.time()
            res = simulate(model, signs, d0, light_b, light_c, run_cfg, k, p["base_seed"] + 1000 * seed + 7,
                           device, record=record)
            fail = res["crossed"].float().mean().item() * 100
            tag = {"attack": variant["name"]} if variant else {}
            logger.log(exp="planner", lighting=lighting_name, **tag, seed=seed, size=size, k=k, runs=R,
                       stop_failure_rate=fail,
                       timeouts=int(res["timeout"].sum()),
                       v_line_kmh_mean=res["v_line_kmh"].mean().item(),
                       overrun_m_mean=res["overrun_m"].mean().item(),
                       frac_frames_stop=res["frac_frames_stop"].mean().item() * 100,
                       frac_frames_s80=res["frac_frames_s80"].mean().item() * 100,
                       per_run={key: [None if np.isnan(x) else round(float(x), 4) for x in res[key].tolist()]
                                for key in ("v_line_kmh", "overrun_m", "stop_position_m",
                                            "first_stop_decision_m", "frac_frames_stop", "frac_frames_s80")},
                       crossed=[bool(x) for x in res["crossed"].tolist()],
                       img_idx=img_idx.tolist(), d0=[round(float(x), 3) for x in d0.tolist()],
                       sec=round(time.time() - tic, 1))
            print(f"[sim] {lighting_name:7s} {tag.get('attack', 'phase2'):15s} seed {seed} patch {size:4.0%} k={k}: "
                  f"stop failure {fail:5.1f}%  "
                  f"speed at line {res['v_line_kmh'].mean():5.1f} km/h  "
                  f"Stop frames {100 * res['frac_frames_stop'].mean():5.1f}%  "
                  f"S80 frames {100 * res['frac_frames_s80'].mean():5.1f}%  ({time.time() - tic:.0f}s)")
            if record:
                tr = res["trace"]
                traces[f"s{seed}_p{round(size * 100)}_k{k}_v"] = tr["v"].numpy().astype(np.float32)
                traces[f"s{seed}_p{round(size * 100)}_k{k}_d"] = tr["d"].numpy().astype(np.float32)
                traces[f"s{seed}_p{round(size * 100)}_k{k}_dec"] = tr["decision"].numpy().astype(np.int16)
                traces[f"s{seed}_p{round(size * 100)}_k{k}_t"] = tr["t"].numpy().astype(np.float32)
    if traces:
        path = out_path(cfg, "results", "examples", ("smoke_" if smoke else "") + "planner_traces.npz")
        np.savez_compressed(path, **traces)
        print(f"saved traces to {path}")


if __name__ == "__main__":
    main()
