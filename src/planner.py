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

import numpy as np
import torch

from src.attacks import apply_patch, fixed_locations, patch_side, sample_locations
from src.data import class_subset, load_split, to_float
from src.eot import EOT
from src.models import load_model
from src.patch import patch_file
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


@torch.no_grad()
def simulate(model, signs: torch.Tensor, d0: torch.Tensor, light_b: torch.Tensor, light_c: torch.Tensor,
             cfg: dict, k: int, frame_seed: int, device, record: bool = False) -> dict:
    """Simulate R approaches at once.

    signs   [R,3,64,64] float in [0,1]: the sign each run approaches, patch ALREADY applied
    d0      [R] start distance (m); light_b/light_c [R]: per-run brightness offset / contrast
    Returns per-run tensors (CPU) and, if record, per-frame traces [T, R].
    """
    p, cam, ctl, rd = cfg["planner"], cfg["planner"]["camera"], cfg["planner"]["controller"], cfg["planner"]["render"]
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
            frames = eot(signs[idx], prm)                                   # geometry, lighting, blur
            frames = (frames + noise[ic].to(device) * nstd[ic].to(device).view(n, 1, 1, 1)).clamp(0, 1)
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
        "frac_frames_stop": (n_stop / n_frames.clamp_min(1)).cpu(),
        "frac_frames_s80": (n_s80 / n_frames.clamp_min(1)).cpu(),
    }
    if record:
        out["trace"] = {key: torch.stack(val) if key != "t" else torch.tensor(val) for key, val in tr.items()}
    return out


def main() -> None:
    ap = base_argparser("Phase 5: approach simulator")
    ap.add_argument("--strong", action="store_true",
                    help="Phase 2b: re-run the 10%% approaches with every stronger patch in configs/strong.yaml "
                         "(rows tagged attack=<variant>; the saved traces are not touched)")
    args = ap.parse_args()
    cfg = config_from_args(args)
    p, smoke = cfg["planner"], args.smoke
    device = get_device()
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
