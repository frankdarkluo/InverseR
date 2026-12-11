from collections import defaultdict
from typing import Literal

import numpy as np
from pydantic import Field

from inverser.schemas import Record


class ContactScore(Record):
    matched: int = Field(ge=0)
    false_positive: int = Field(ge=0)
    false_negative: int = Field(ge=0)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    matched_order_correct: bool
    exact_sequence: bool


class ForwardScore(Record):
    evaluated_ball_times: int = Field(ge=0)
    status_mismatches: int = Field(ge=0)
    moving_position_comparisons: int = Field(ge=0)
    static_position_comparisons: int = Field(ge=0)
    moving_mean_error_m: float | None
    static_mean_error_m: float | None
    maximum_position_error_m: float | None
    positions_success: bool
    resting_success: bool
    resting_max_position_error_m: float | None
    contacts: ContactScore


class PairedMeasurement(Record):
    pair_id: str
    group_id: str
    a: float
    b: float


class PairedSummary(Record):
    paired_rows: int
    independent_groups: int
    weighting: Literal["equal_source_layout_groups"] = "equal_source_layout_groups"
    mean_difference_a_minus_b: float
    confidence_level: float
    confidence_interval: tuple[float, float] | None
    bootstrap_seed: int
    bootstrap_repetitions: int


def summarize_paired(
    rows: tuple[PairedMeasurement, ...],
    *,
    seed: int,
    repetitions: int = 1000,
    confidence_level: float = 0.95,
) -> PairedSummary:
    if not rows or len({row.pair_id for row in rows}) != len(rows):
        raise ValueError("Paired statistics require nonempty distinct pair IDs")
    if seed < 0 or not 100 <= repetitions <= 20000 or not 0 < confidence_level < 1:
        raise ValueError("Invalid bootstrap seed, repetitions or confidence level")
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row.group_id].append(row.a - row.b)
    differences = np.asarray([np.mean(grouped[key]) for key in sorted(grouped)], dtype=np.float64)
    interval = None
    if len(differences) >= 2:
        rng = np.random.default_rng(seed)
        boot = [
            float(np.mean(differences[rng.integers(0, len(differences), size=len(differences))]))
            for _ in range(repetitions)
        ]
        tail = (1 - confidence_level) / 2
        lo, hi = np.quantile(boot, (tail, 1 - tail))
        interval = float(lo), float(hi)
    return PairedSummary(
        paired_rows=len(rows),
        independent_groups=len(grouped),
        mean_difference_a_minus_b=float(np.mean(differences)),
        confidence_level=confidence_level,
        confidence_interval=interval,
        bootstrap_seed=seed,
        bootstrap_repetitions=repetitions,
    )
