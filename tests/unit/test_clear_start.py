"""Unit checks for the `coil_clear` start of the smooth stage: bridges clear of the whole block."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from gnome3d.pipeline.ib.start import coil_clear_start, coil_start
from gnome3d.settings import Settings
from gnome3d.types import BoolArray, F32Array

R = 0.7


def chain(
    anchors: list[tuple[int, tuple[float, float, float]]], n: int
) -> tuple[F32Array, BoolArray, F32Array]:
    """A chain of n beads with the anchors at their positions and its n - 1 bond targets at one."""
    pos = np.zeros((n, 3), dtype=np.float32)
    fixed = np.zeros(n, dtype=np.bool_)
    for i, p in anchors:
        pos[i] = p
        fixed[i] = True
    return pos, fixed, np.ones(n - 1, dtype=np.float32)


def crossings(pos: F32Array, first: range, second: range) -> int:
    """Counts the bead pairs of two stretches closer than the clearance."""
    a, b = cKDTree(pos[list(first)]), cKDTree(pos[list(second)])
    return int(a.count_neighbors(b, R - 1e-9))


@pytest.fixture
def crossed() -> tuple[F32Array, BoolArray, F32Array]:
    """Two gaps of 30 beads whose ends are close: anchors 0 and 31 near each other, 32 and 63 near them."""
    return chain(
        [(0, (0.0, 0, 0)), (31, (1.0, 0, 0)), (32, (1.0, 1.0, 0)), (63, (0.0, 1.0, 0))], 64
    )


def test_a_chain_of_one_gap_starts_as_the_coil(
    crossed: tuple[F32Array, BoolArray, F32Array],
) -> None:
    pos, fixed, dtn = chain([(0, (0.0, 0, 0)), (20, (4.0, 0, 0))], 21)
    a = coil_start(pos, fixed, dtn, R, np.random.default_rng(3))
    b, unclear = coil_clear_start(pos, fixed, dtn, R, np.random.default_rng(3))
    assert np.array_equal(a, b), "one gap between two anchors sees the same beads under both rules"
    assert unclear == 0, "a lone gap finds a clear draw for every bead"


def test_two_gaps_with_close_ends_do_not_cross(
    crossed: tuple[F32Array, BoolArray, F32Array],
) -> None:
    pos, fixed, dtn = crossed
    first, second = range(1, 31), range(33, 63)
    coil = sum(
        crossings(coil_start(pos, fixed, dtn, R, np.random.default_rng(k)), first, second)
        for k in range(20)
    )
    clear = 0
    for k in range(20):
        out, _ = coil_clear_start(pos, fixed, dtn, R, np.random.default_rng(k))
        clear += crossings(out, first, second)
    assert coil > 0, f"the coil crosses two gaps with close ends: {coil} pairs over 20 draws"
    assert clear < coil / 4, f"the clear start crosses them far less: {clear} against {coil}"


def test_the_anchors_stay_and_the_start_is_seeded(
    crossed: tuple[F32Array, BoolArray, F32Array],
) -> None:
    pos, fixed, dtn = crossed
    a, _ = coil_clear_start(pos, fixed, dtn, R, np.random.default_rng(7))
    b, _ = coil_clear_start(pos, fixed, dtn, R, np.random.default_rng(7))
    assert np.array_equal(a[fixed], pos[fixed]), "the anchors keep their positions"
    assert np.array_equal(a, b), "one seed gives one start"


def test_a_chain_without_anchors_grows_two_tails() -> None:
    pos, fixed, dtn = chain([], 41)
    out, unclear = coil_clear_start(pos, fixed, dtn, R, np.random.default_rng(1))
    bonds = np.linalg.norm(np.diff(out, axis=0), axis=1)
    assert np.allclose(bonds, 1.0, atol=1e-5), "a tail keeps every bond at its target"
    pairs = cKDTree(out).query_pairs(R - 1e-6)
    assert unclear == 0 and not pairs, "a free tail finds a clear draw for every bead"


def test_the_loader_takes_coil_clear() -> None:
    s = Settings.from_dict({"simulation_arcs_smooth": {"start": "coil_clear"}})
    assert s.smooth_start == "coil_clear", "coil_clear is a value of the start"
    with pytest.raises(ValueError, match="coil_clear"):
        Settings.from_dict({"simulation_arcs_smooth": {"start": "spiral"}})
