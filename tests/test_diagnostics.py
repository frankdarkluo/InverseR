import pytest

from inverser.diagnostics import PairedMeasurement, summarize_paired
from inverser.metrics import endpoint_loss
from inverser.schemas import BallPosition, Layout


def positions(cue=(0.3, 0.5), reds=((0.8, 1.0), (1.1, 2.0))):
    return Layout(
        balls=(BallPosition(ball_id="cue", kind="cue", xy_m=cue),)
        + tuple(
            BallPosition(ball_id=f"red_{index}", kind="red", xy_m=xy)
            for index, xy in enumerate(reds)
        )
    )


def test_loss_preserves_red_exchangeability_max_error_and_status():
    target = positions()
    assert (
        endpoint_loss(
            positions(reds=((1.1, 2.0), (0.8, 1.0))),
            target,
            ball_radius_m=0.05,
            table_diagonal_m=4,
        )
        == 0
    )
    assert endpoint_loss(
        positions(cue=(0.4, 0.5)), target, ball_radius_m=0.05, table_diagonal_m=4
    ) == pytest.approx(2)
    pocketed = target.model_copy(
        update={
            "balls": target.balls[:2]
            + (BallPosition(ball_id="red_1", kind="red", status="pocketed"),)
        }
    )
    assert endpoint_loss(pocketed, target, ball_radius_m=0.05, table_diagonal_m=4) == 81
    with pytest.raises(ValueError, match="same-type"):
        endpoint_loss(positions(reds=()), target, ball_radius_m=0.05, table_diagonal_m=4)


def test_paired_statistics_cluster_variants_and_are_reproducible():
    rows = (
        PairedMeasurement(pair_id="a-1", group_id="layout-a", a=4, b=0),
        PairedMeasurement(pair_id="a-2", group_id="layout-a", a=4, b=0),
        PairedMeasurement(pair_id="b-1", group_id="layout-b", a=0, b=0),
    )
    result = summarize_paired(rows, seed=9)
    assert result.paired_rows == 3 and result.independent_groups == 2
    assert result.mean_difference_a_minus_b == 2
    assert result == summarize_paired(tuple(reversed(rows)), seed=9)
    assert summarize_paired(rows[:2], seed=9).confidence_interval is None
    with pytest.raises(ValueError, match="distinct"):
        summarize_paired((rows[0], rows[0]), seed=9)
