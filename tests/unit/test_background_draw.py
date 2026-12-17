"""Unit checks for `[springs] background_draw`, the held pairs of the joint solve at their distance in the start."""

from __future__ import annotations

import numpy as np
import pytest

from gnome3d.pipeline.ib.nodes import start_targets
from gnome3d.polymer import PolymerLaw
from gnome3d.settings import Settings
from gnome3d.types import F64Array, I64Array

LAW = PolymerLaw(nu=0.5, s0_bp=1000, q_half=1.0)


@pytest.fixture
def setup() -> tuple[F64Array, F64Array, I64Array, Settings]:
    """Four nodes 4 kb apart on a line in 3D, one loop, two held pairs, one free pair."""
    mid = np.array([0, 4_000, 8_000, 12_000], dtype=np.int64)
    pos = np.array([[0.0, 0, 0], [3.0, 0, 0], [3.5, 0, 0], [30.0, 0, 0]])
    exp = np.zeros((4, 4))
    exp[0, 1] = exp[1, 0] = 1.5  # a loop
    exp[0, 2] = exp[2, 0] = -2.0  # held, start distance 3.5
    exp[1, 2] = exp[2, 1] = -2.0  # held, start distance 0.5, clipped to one bead
    exp[0, 3] = exp[3, 0] = -3.0  # held, start distance 30, clipped to two backgrounds
    exp[1, 3] = exp[3, 1] = -0.5  # no spring
    exp[2, 3] = exp[3, 2] = -0.5
    s = Settings()
    s.heatmap_distance_stretching = 2.0
    return exp, pos, mid, s


def test_a_held_pair_takes_its_distance_in_the_start(
    setup: tuple[F64Array, F64Array, I64Array, Settings],
) -> None:
    exp, pos, mid, s = setup
    out = start_targets(exp, pos, mid, LAW, s).targets
    assert out[0, 2] == pytest.approx(-3.5), (
        "a held pair inside the bounds takes minus its start distance"
    )
    assert out[2, 0] == out[0, 2], "the matrix stays symmetric"


def test_a_drawn_target_is_clipped_to_one_bead_and_to_the_stretched_background(
    setup: tuple[F64Array, F64Array, I64Array, Settings],
) -> None:
    exp, pos, mid, s = setup
    r = start_targets(exp, pos, mid, LAW, s)
    assert r.targets[1, 2] == pytest.approx(-1.0), (
        "a start distance under one bead is held at one bead"
    )
    background = (12_000 / 1000) ** 0.5
    assert r.targets[0, 3] == pytest.approx(-2.0 * background), (
        "a start distance over the bound is held at it"
    )
    assert r.held == 3 and r.clipped == 2, "three pairs are held and two of them clipped"


def test_loops_free_pairs_and_the_diagonal_are_left_as_they_are(
    setup: tuple[F64Array, F64Array, I64Array, Settings],
) -> None:
    exp, pos, mid, s = setup
    out = start_targets(exp, pos, mid, LAW, s).targets
    assert out[0, 1] == 1.5, "a loop keeps its target"
    assert out[1, 3] == -0.5 and out[2, 3] == -0.5, "a pair without a spring keeps its marker"
    assert (np.diag(out) == 0).all(), "the diagonal stays zero"
    assert exp[0, 2] == -2.0, "the input matrix is not changed"


def test_a_matrix_without_held_pairs_comes_back_unchanged() -> None:
    exp = np.array([[0.0, 1.2], [1.2, 0.0]])
    r = start_targets(exp, np.zeros((2, 3)), np.array([0, 5_000], dtype=np.int64), LAW, Settings())
    assert np.array_equal(r.targets, exp) and r.held == 0, (
        "a matrix of loops alone is returned as it is"
    )


@pytest.mark.parametrize(("uniform", "start"), [(False, "maxent"), (True, "centroid")])
def test_the_key_is_refused_without_the_uniform_chain_and_the_maxent_start(
    uniform: bool, start: str
) -> None:
    config: dict[str, dict[str, object]] = {
        "main": {"uniform_chain": uniform},
        "springs": {"background_draw": True},
        "simulation_arcs": {"start": start, "scope": "chromosome", "solver": "lbfgs"},
    }
    with pytest.raises(ValueError, match="background_draw"):
        Settings.from_dict(config)


def test_the_key_passes_on_the_uniform_chain_with_the_maxent_start() -> None:
    config: dict[str, dict[str, object]] = {
        "main": {"uniform_chain": True},
        "springs": {"background_draw": True},
        "simulation_arcs": {"start": "maxent", "scope": "chromosome", "solver": "lbfgs"},
    }
    assert Settings.from_dict(config).background_draw, (
        "the uniform chain with the maxent start reads the key"
    )
