# -*- coding: utf-8 -*-
"""
PhysioNet 2012 stream with dataset-level calibration and optional training-only
scene sampling.

This file acts as an engineering proxy for the paper's edge-side LLM:
- derive raw urgency/privacy/complexity from each record
- calibrate them by dataset-level empirical CDF so the 3 dimensions are comparable
- assign a recommended channel by argmax over calibrated scores
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import os
import glob
import bisect
import numpy as np


def _clip01(x: float) -> float:
    return float(np.clip(float(x), 0.0, 1.0))


@dataclass
class RecordDemand:
    record_id: str
    urgency: float
    privacy: float
    complexity: float
    channel: str = ""
    deadline_offset: int = 0


@dataclass
class _Meta:
    path: str
    rid: str
    urg_raw: float
    priv_raw: float
    comp_raw: float
    urg_cal: float = 0.0
    priv_cal: float = 0.0
    comp_cal: float = 0.0
    dominant: str = "NOR"


class EmpiricalCDF:
    def __init__(self, values: List[float]):
        arr = np.asarray(list(values), dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            arr = np.asarray([0.0, 1.0], dtype=np.float64)
        self.sorted = np.sort(arr)
        self.n = int(self.sorted.size)

    def __call__(self, x: float) -> float:
        i = bisect.bisect_right(self.sorted.tolist(), float(x))
        return float(np.clip((i + 0.5) / float(self.n + 1), 0.0, 1.0))


def _parse_outcomes(outcomes_path: str) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    if (not outcomes_path) or (not os.path.isfile(outcomes_path)):
        return out
    with open(outcomes_path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split(",")
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != len(header):
                continue
            d = {header[i]: parts[i] for i in range(len(header))}
            rid = str(d.get("RecordID", "")).strip()
            if not rid:
                continue
            def _f(key: str) -> float:
                try:
                    return float(d.get(key, "nan"))
                except Exception:
                    return float("nan")
            out[rid] = {
                "saps": _f("SAPS-I"),
                "sofa": _f("SOFA"),
                "los": _f("Length_of_stay"),
                "death": _f("In-hospital_death"),
            }
    return out


def derive_raw_scores(timeseries: List[Tuple[str, float, float]],
                      outcome: Optional[Dict[str, float]],
                      rng: np.random.RandomState) -> Tuple[float, float, float]:
    if not timeseries:
        u = 0.35 + 0.10 * rng.rand()
        p = 0.35 + 0.10 * rng.rand()
        c = 0.35 + 0.10 * rng.rand()
        return _clip01(u), _clip01(p), _clip01(c)

    params = [p for (p, _, _) in timeseries]
    vals = np.asarray([v for (_, _, v) in timeseries], dtype=np.float32)
    n_points = len(params)
    n_unique = len(set(params))

    length_score = float(np.clip(np.log1p(n_points) / np.log1p(220.0), 0.0, 1.0))
    variety_score = float(np.clip(n_unique / 35.0, 0.0, 1.0))
    complexity = _clip01(0.08 + 0.44 * length_score + 0.48 * variety_score)

    if vals.size > 0:
        abnormal = float(np.mean(np.abs(vals) > 2.0))
        extreme = float(np.mean(np.abs(vals) > 3.0))
        volatility = float(np.clip(np.std(vals) / 3.0, 0.0, 1.0))
    else:
        abnormal = 0.0
        extreme = 0.0
        volatility = 0.0

    severity = 0.0
    los_norm = 0.0
    death_boost = 0.0
    if outcome:
        death = outcome.get("death", float("nan"))
        sofa = outcome.get("sofa", float("nan"))
        saps = outcome.get("saps", float("nan"))
        los = outcome.get("los", float("nan"))
        if not np.isnan(death):
            death_boost = float(np.clip(death, 0.0, 1.0))
            severity += 0.45 * death_boost
        if not np.isnan(sofa):
            severity += 0.30 * float(np.clip(sofa / 20.0, 0.0, 1.0))
        if not np.isnan(saps):
            severity += 0.25 * float(np.clip(saps / 60.0, 0.0, 1.0))
        if not np.isnan(los):
            los_norm = float(np.clip(los / 30.0, 0.0, 1.0))
    severity = _clip01(severity)

    urgency = _clip01(0.08 + 0.34 * abnormal + 0.16 * extreme + 0.22 * severity + 0.10 * volatility + 0.10 * complexity)
    privacy = _clip01(0.08 + 0.40 * severity + 0.18 * complexity + 0.10 * extreme + 0.12 * los_norm + 0.08 * death_boost)
    return float(urgency), float(privacy), float(complexity)


class PhysioNet2012Stream:
    def __init__(self,
                 set_dir: str,
                 outcomes_path: str,
                 seed: int = 0,
                 shuffle: bool = True,
                 cache: bool = True,
                 calib_scan_limit: int = 5000):
        self.set_dir = str(set_dir)
        self.outcomes_path = str(outcomes_path)
        self.rng = np.random.RandomState(int(seed))
        self.shuffle = bool(shuffle)
        self.cache = bool(cache)
        self.scene_mode = "real"  # training-only curriculum; deployment should keep 'real'
        self._files: List[str] = sorted(glob.glob(os.path.join(self.set_dir, "*.txt")))
        self._n = len(self._files)
        self._idx = 0
        self._outcomes = _parse_outcomes(self.outcomes_path)
        self._cache_ts: Dict[str, List[Tuple[str, float, float]]] = {}
        self._metas: List[_Meta] = []
        self._buckets: Dict[str, List[int]] = {"SEC": [], "URG": [], "NOR": []}
        if self.shuffle:
            self.rng.shuffle(self._files)
        self._build_calibrator(int(calib_scan_limit))

    def __len__(self) -> int:
        return int(self._n)

    def set_scene_mode(self, mode: str) -> None:
        self.scene_mode = str(mode or "real")

    @staticmethod
    def _target_mix_for_mode(mode: str) -> Optional[Tuple[float, float, float]]:
        mode = str(mode or "real")
        if mode == "balanced":
            return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        if mode == "sec_heavy":
            return (0.70, 0.18, 0.12)
        if mode == "urg_heavy":
            return (0.12, 0.70, 0.18)
        if mode == "nor_heavy":
            return (0.12, 0.18, 0.70)
        return None

    def _sample_from_bucket(self, ch: str) -> _Meta:
        bucket = self._buckets.get(str(ch), []) or [i for i in range(len(self._metas))]
        return self._metas[int(self.rng.choice(bucket))]

    def _read_timeseries(self, path: str) -> List[Tuple[str, float, float]]:
        rid = os.path.splitext(os.path.basename(path))[0]
        if self.cache and rid in self._cache_ts:
            return self._cache_ts[rid]
        ts: List[Tuple[str, float, float]] = []
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                _ = f.readline()
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(",")
                    if len(parts) < 3:
                        continue
                    t_str, p, v_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
                    try:
                        hh, mm = t_str.split(":")
                        t = float(hh) + float(mm) / 60.0
                    except Exception:
                        t = 0.0
                    try:
                        v = float(v_str)
                    except Exception:
                        continue
                    ts.append((p, t, v))
        except Exception:
            ts = []
        if self.cache:
            self._cache_ts[rid] = ts
        return ts

    def _build_calibrator(self, scan_limit: int) -> None:
        files = self._files[: int(min(max(1, scan_limit), max(1, len(self._files))))]
        urgs: List[float] = []
        privs: List[float] = []
        comps: List[float] = []
        metas: List[_Meta] = []
        for path in files:
            rid = os.path.splitext(os.path.basename(path))[0]
            ts = self._read_timeseries(path)
            out = self._outcomes.get(rid, None)
            urg, priv, comp = derive_raw_scores(ts, out, self.rng)
            urgs.append(float(urg)); privs.append(float(priv)); comps.append(float(comp))
            metas.append(_Meta(path=path, rid=rid, urg_raw=float(urg), priv_raw=float(priv), comp_raw=float(comp)))
        self._cdf_u = EmpiricalCDF(urgs)
        self._cdf_p = EmpiricalCDF(privs)
        self._cdf_c = EmpiricalCDF(comps)
        self._metas = metas
        self._rid_to_meta: Dict[str, _Meta] = {}
        for i, m in enumerate(self._metas):
            m.urg_cal = self._cdf_u(m.urg_raw)
            m.priv_cal = self._cdf_p(m.priv_raw)
            m.comp_cal = self._cdf_c(m.comp_raw)
            if m.priv_cal >= m.urg_cal and m.priv_cal >= m.comp_cal:
                m.dominant = "SEC"
            elif m.urg_cal >= m.priv_cal and m.urg_cal >= m.comp_cal:
                m.dominant = "URG"
            else:
                m.dominant = "NOR"
            self._buckets[m.dominant].append(i)
            self._rid_to_meta[m.rid] = m

    def _sample_meta(self) -> _Meta:
        if self._n == 0 or not self._metas:
            urg = 0.2 + 0.6 * self.rng.rand(); priv = 0.2 + 0.6 * self.rng.rand(); comp = 0.2 + 0.6 * self.rng.rand()
            m = _Meta(path="", rid="synthetic", urg_raw=float(urg), priv_raw=float(priv), comp_raw=float(comp))
            m.urg_cal, m.priv_cal, m.comp_cal = float(urg), float(priv), float(comp)
            m.dominant = "SEC" if priv >= urg and priv >= comp else ("URG" if urg >= priv and urg >= comp else "NOR")
            return m

        mode = str(self.scene_mode or "real")
        if mode == "real":
            if self._idx >= self._n:
                self._idx = 0
                if self.shuffle:
                    self.rng.shuffle(self._files)
            path = self._files[self._idx]; self._idx += 1
            rid = os.path.splitext(os.path.basename(path))[0]
            return self._rid_to_meta.get(rid, self._metas[0])

        mix = self._target_mix_for_mode(mode)
        if mix is None:
            target = {"SEC": 1/3, "URG": 1/3, "NOR": 1/3}
        else:
            target = {"SEC": mix[0], "URG": mix[1], "NOR": mix[2]}
        r = self.rng.rand(); acc = 0.0; choose = "NOR"
        for ch in ("SEC", "URG", "NOR"):
            acc += target[ch]
            if r <= acc:
                choose = ch
                break
        return self._sample_from_bucket(choose)

    def sample_batch(self,
                     batch_size: int,
                     q_priv: float = 0.80,
                     q_urg: float = 0.80,
                     min_thr: float = 0.55,
                     sec_deadline_range: Tuple[int, int] = (10, 20),
                     urg_deadline_range: Tuple[int, int] = (2, 6),
                     nor_deadline_range: Tuple[int, int] = (6, 12),
                     enforce_mix: Optional[Tuple[float, float, float]] = None,
                     enforce_min_per_ch: int = 0,
                     deadline_compress: float = 1.0) -> List[RecordDemand]:
        bs = max(1, int(batch_size))
        c = float(max(1e-3, deadline_compress))
        out: List[RecordDemand] = []
        mix = enforce_mix
        if mix is None:
            mix = self._target_mix_for_mode(self.scene_mode)
        metas: List[_Meta] = []
        if mix is not None and self._metas:
            arr = np.asarray(mix, dtype=np.float64)
            arr = np.clip(arr, 0.0, None)
            if float(arr.sum()) <= 1e-12:
                arr = np.asarray([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
            arr = arr / float(arr.sum())
            counts = np.floor(arr * float(bs)).astype(int)
            residue = int(bs - int(counts.sum()))
            frac = arr * float(bs) - counts.astype(np.float64)
            if residue > 0:
                for idx in np.argsort(-frac)[:residue]:
                    counts[int(idx)] += 1
            if int(enforce_min_per_ch) > 0 and bs >= 3 * int(enforce_min_per_ch):
                min_cnt = int(enforce_min_per_ch)
                for idx in range(3):
                    if counts[idx] >= min_cnt:
                        continue
                    need = min_cnt - int(counts[idx])
                    while need > 0:
                        donor = int(np.argmax(counts))
                        if donor == idx or counts[donor] <= min_cnt:
                            break
                        counts[donor] -= 1
                        counts[idx] += 1
                        need -= 1
            for idx, ch in enumerate(("SEC", "URG", "NOR")):
                metas.extend([self._sample_from_bucket(ch) for _ in range(int(counts[idx]))])
            self.rng.shuffle(metas)
        else:
            metas = [self._sample_meta() for _ in range(bs)]

        for m in metas:
            p = float(m.priv_cal); u = float(m.urg_cal); cc = float(m.comp_cal)
            if p >= u and p >= cc:
                ch = "SEC"; lo, hi = sec_deadline_range
            elif u >= p and u >= cc:
                ch = "URG"; lo, hi = urg_deadline_range
            else:
                ch = "NOR"; lo, hi = nor_deadline_range
            lo = int(max(1, lo)); hi = int(max(lo + 1, hi))
            off = int(self.rng.randint(lo, hi))
            out.append(RecordDemand(
                record_id=str(m.rid), urgency=u, privacy=p, complexity=cc,
                channel=ch, deadline_offset=int(max(1, round(float(off) * c))),
            ))
        return out

