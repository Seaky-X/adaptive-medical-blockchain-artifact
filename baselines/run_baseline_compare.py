# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List

from baselines.common import CHANNELS, SimConfig, generate_arrivals, jain, pop_block, queue_stats, round_reward, target_channel
from baselines.medge_chain_style import MEdgeChainStylePolicy
from baselines.mc_dsc_style import MCDSCStylePolicy


def parse_list(s: str) -> List[str]:
    return [x.strip() for x in str(s).replace(";", ",").split(",") if x.strip()]


def choose_channel(channel_mode: str, stats: Dict[str, Dict[str, float]], round_id: int) -> str:
    mode = str(channel_mode or "policy").strip()
    if mode in CHANNELS:
        return mode
    if mode == "target":
        return target_channel(stats)
    if mode == "max_queue":
        return max(CHANNELS, key=lambda ch: stats[ch]["q"])
    if mode == "max_overdue":
        return max(CHANNELS, key=lambda ch: stats[ch]["overdue"])
    if mode == "max_pressure":
        return max(
            CHANNELS,
            key=lambda ch: 0.55 * min(1.0, stats[ch]["q"] / 180.0)
            + 0.30 * stats[ch]["overdue_frac"]
            + 0.15 * min(1.0, stats[ch]["oldest"] / 20.0),
        )
    if mode == "round_robin":
        return CHANNELS[int(round_id) % len(CHANNELS)]
    raise ValueError(f"unsupported channel_mode: {channel_mode}")


def policy_action(policy, pools: Dict[str, List], stats: Dict[str, Dict[str, float]], cfg: SimConfig, round_id: int, channel_mode: str):
    mode = str(channel_mode or "policy").strip()
    if mode == "policy":
        return policy.select(pools, stats, cfg, round_id)
    ch = choose_channel(mode, stats, round_id)
    if not hasattr(policy, "configure"):
        raise TypeError(f"policy {policy!r} does not expose configure(ch, cfg)")
    return policy.configure(ch, cfg)


def method_name(policy, channel_mode: str) -> str:
    mode = str(channel_mode or "policy").strip()
    if mode == "policy":
        return policy.name
    return f"{policy.name}_cfg_only_{mode}"


def simulate(policy, seed: int, scene: str, cfg: SimConfig, channel_mode: str = "policy") -> Dict[str, float]:
    scene_offsets = {
        "real": 101,
        "balanced": 202,
        "sec_heavy": 303,
        "urg_heavy": 404,
        "nor_heavy": 505,
    }
    rng = random.Random(int(seed) * 1009 + scene_offsets.get(str(scene), 999))
    pools = {ch: [] for ch in CHANNELS}
    next_tx_id = 0
    totals = {
        "reward": 0.0,
        "match": 0.0,
        "phi": 0.0,
        "s": 0.0,
        "d": 0.0,
        "e": 0.0,
        "used": 0.0,
        "m": 0.0,
        "n": 0.0,
        "overdue": 0.0,
        "pool": 0.0,
    }
    target_counts = {ch: 0 for ch in CHANNELS}
    target_hits = {ch: 0 for ch in CHANNELS}
    served = {ch: 0 for ch in CHANNELS}
    incoming = {ch: 0 for ch in CHANNELS}
    for t in range(cfg.steps):
        arrivals, next_tx_id = generate_arrivals(rng, t, cfg, scene, next_tx_id)
        for tx in arrivals:
            pools[tx.ch].append(tx)
            incoming[tx.ch] += 1
        stats = queue_stats(pools, t)
        target = target_channel(stats)
        action = policy_action(policy, pools, stats, cfg, t, channel_mode)
        target_counts[target] += 1
        target_hits[target] += int(action.ch == target)
        block = pop_block(pools, action.ch, action.n)
        served[action.ch] += len(block)
        rm = round_reward(action.ch, target, block, action.m, action.n, cfg, pools, t)
        totals["reward"] += rm.reward
        totals["match"] += rm.match
        totals["phi"] += rm.phi
        totals["s"] += rm.s_score
        totals["d"] += rm.d_score
        totals["e"] += rm.e_score
        totals["used"] += rm.used
        totals["m"] += rm.m
        totals["n"] += rm.n
        totals["overdue"] += rm.overdue_total
        totals["pool"] += rm.pool_total
    denom = max(1, cfg.steps)
    macro_parts = [target_hits[ch] / target_counts[ch] for ch in CHANNELS if target_counts[ch] > 0]
    service_rates = [min(1.0, served[ch] / max(1, incoming[ch])) for ch in CHANNELS]
    used_mean = totals["used"] / denom
    m_mean = totals["m"] / denom
    n_mean = totals["n"] / denom
    row = {
        "method": method_name(policy, channel_mode),
        "seed": int(seed),
        "scene": scene,
        "channel_mode": str(channel_mode or "policy"),
        "reward": totals["reward"] / denom,
        "match": totals["match"] / denom,
        "macro": mean(macro_parts) if macro_parts else 0.0,
        "phi": totals["phi"] / denom,
        "S": totals["s"] / denom,
        "D": totals["d"] / denom,
        "E": totals["e"] / denom,
        "used": used_mean,
        "m_mean": m_mean,
        "n_mean": n_mean,
        "resource_eff": used_mean / max(1e-9, m_mean * n_mean),
        "pool_mean": totals["pool"] / denom,
        "overdue_mean": totals["overdue"] / denom,
        "service_fairness": jain(service_rates),
        "service_sec": service_rates[0],
        "service_urg": service_rates[1],
        "service_nor": service_rates[2],
    }
    return row


def summarize(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    keys = [k for k in rows[0].keys() if k not in {"method", "seed", "scene", "channel_mode"}]
    groups = sorted({(r["method"], r["channel_mode"], r["scene"]) for r in rows})
    out = []
    for method, channel_mode, scene in groups:
        subset = [r for r in rows if r["method"] == method and r["channel_mode"] == channel_mode and r["scene"] == scene]
        item = {"method": method, "channel_mode": channel_mode, "scene": scene, "n": len(subset)}
        for k in keys:
            vals = [float(r[k]) for r in subset]
            item[f"{k}_mean"] = mean(vals)
            item[f"{k}_std"] = stdev(vals) if len(vals) > 1 else 0.0
        out.append(item)
    return out


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,42")
    ap.add_argument("--scenes", default="real,balanced,sec_heavy,urg_heavy,nor_heavy")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--tx_gen_rate", type=int, default=120)
    ap.add_argument("--m_min", type=int, default=4)
    ap.add_argument("--m_max", type=int, default=11)
    ap.add_argument("--n_min", type=int, default=20)
    ap.add_argument("--n_max", type=int, default=220)
    ap.add_argument("--formula_mode", default="calibrated", choices=["strict", "calibrated", "both"])
    ap.add_argument(
        "--channel_mode",
        default="policy",
        choices=["policy", "target", "max_pressure", "max_queue", "max_overdue", "round_robin", "SEC", "URG", "NOR"],
        help="policy keeps each baseline's own channel rule; target/max_* make a cfg-only fair comparison.",
    )
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    seeds = [int(x) for x in parse_list(args.seeds)]
    scenes = parse_list(args.scenes)
    cfg = SimConfig(
        steps=int(args.steps),
        tx_gen_rate=int(args.tx_gen_rate),
        m_min=int(args.m_min),
        m_max=int(args.m_max),
        n_min=int(args.n_min),
        n_max=int(args.n_max),
    )
    modes = ["strict", "calibrated"] if args.formula_mode == "both" else [str(args.formula_mode)]
    policies = []
    for mode in modes:
        policies.extend([MEdgeChainStylePolicy(formula_mode=mode), MCDSCStylePolicy(formula_mode=mode)])
    rows: List[Dict[str, float]] = []
    for seed in seeds:
        for scene in scenes:
            for policy in policies:
                rows.append(simulate(policy, seed, scene, cfg, channel_mode=args.channel_mode))
    out_dir = Path(args.out_dir)
    write_csv(out_dir / "by_seed.csv", rows)
    write_csv(out_dir / "summary.csv", summarize(rows))
    (out_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {out_dir / 'by_seed.csv'}")
    print(f"[OK] wrote {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
