# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Dict

import numpy as np


def map_committee_requested_size(
    raw_selected_m: int,
    *,
    raw_m_min: int,
    raw_m_max: int,
    validator_count: int,
    committee_min: int = 4,
) -> int:
    validator_count = int(max(committee_min, validator_count))
    raw_m_min = int(max(1, raw_m_min))
    raw_m_max = int(max(raw_m_min, raw_m_max))
    committee_min = int(max(1, min(committee_min, validator_count)))
    raw_selected_m = int(raw_selected_m)
    if raw_m_max <= raw_m_min:
        return int(np.clip(raw_selected_m, committee_min, validator_count))
    ratio = float(raw_selected_m - raw_m_min) / float(max(1, raw_m_max - raw_m_min))
    ratio = float(np.clip(ratio, 0.0, 1.0))
    mapped = int(round(committee_min + ratio * max(0, validator_count - committee_min)))
    return int(np.clip(mapped, committee_min, validator_count))


def map_committee_level(
    level: float,
    *,
    validator_count: int,
    committee_min: int = 4,
) -> int:
    validator_count = int(max(committee_min, validator_count))
    committee_min = int(max(1, min(committee_min, validator_count)))
    level = float(np.clip(level, 0.0, 1.0))
    mapped = int(round(committee_min + level * max(0, validator_count - committee_min)))
    return int(np.clip(mapped, committee_min, validator_count))


def committee_size_to_level(
    committee_size: int,
    *,
    validator_count: int,
    committee_min: int = 4,
) -> float:
    validator_count = int(max(committee_min, validator_count))
    committee_min = int(max(1, min(committee_min, validator_count)))
    committee_size = int(np.clip(int(committee_size), committee_min, validator_count))
    denom = float(max(1, validator_count - committee_min))
    return float(np.clip((float(committee_size) - float(committee_min)) / denom, 0.0, 1.0))


def estimate_committee_honest_count(committee_size: int, malicious_ratio: float) -> int:
    committee_size = int(max(1, committee_size))
    malicious_ratio = float(np.clip(malicious_ratio, 0.0, 0.49))
    honest = int(round(float(committee_size) * max(0.0, 1.0 - malicious_ratio)))
    return int(np.clip(honest, 1, committee_size))


def derive_channel_n_budget_caps(committee_size: int, honest_count: int) -> Dict[str, int]:
    committee_size = int(max(1, committee_size))
    honest_count = int(np.clip(honest_count, 1, committee_size))
    return {
        "SEC": int(80 + 10 * honest_count + 4 * committee_size),
        "URG": int(18 + 3 * honest_count + 2 * committee_size),
        "NOR": int(64 + 8 * honest_count + 4 * committee_size),
    }


def map_budget_level(
    level: float,
    *,
    budget_cap: int,
    budget_floor: int = 0,
) -> int:
    budget_cap = int(max(0, budget_cap))
    budget_floor = int(max(0, min(budget_floor, budget_cap)))
    if budget_cap <= 0:
        return 0
    level = float(np.clip(level, 0.0, 1.0))
    mapped = int(round(float(budget_floor) + level * float(max(0, budget_cap - budget_floor))))
    return int(np.clip(mapped, budget_floor, budget_cap))


def budget_to_level(
    value: int,
    *,
    budget_cap: int,
    budget_floor: int = 0,
) -> float:
    budget_cap = int(max(0, budget_cap))
    budget_floor = int(max(0, min(budget_floor, budget_cap)))
    value = int(np.clip(int(value), budget_floor, budget_cap))
    if budget_cap <= budget_floor:
        return 1.0 if budget_cap > 0 else 0.0
    denom = float(max(1, budget_cap - budget_floor))
    return float(np.clip((float(value) - float(budget_floor)) / denom, 0.0, 1.0))

