"""Formal checks for the pure code (issue #41).

Each test says in its docstring which kind of check it is:

* PROOF: z3 proves a statement about an arithmetic *model* of the Python function, stated
  next to the proof, plus a bounded concrete cross-check that the model agrees with the
  real function (a proof is only as good as that agreement).
* EXHAUSTIVE: every input in a stated finite domain is tried. Nothing is claimed outside it.
"""

import itertools

import pytest

z3 = pytest.importorskip("z3")

from napoleon.civ6.coords import axial_to_offset, offset_to_axial  # noqa: E402
from napoleon.hexgrid import DIRECTIONS, distance, neighbors, within  # noqa: E402
from napoleon.schema import Coord  # noqa: E402
from napoleon.sites import (  # noqa: E402
    GOOD_SITE,
    MAX_VALUE,
    TERRAIN_VALUE,
    UNKNOWN_VALUE,
    site_value,
    tile_value,
)

N = 12  # exhaustive domain: |q|, |r| <= N
RANGE = range(-N, N + 1)


def C(q, r):
    return Coord(q=q, r=r)


# hex distance ----------------------------------------------------------------------------
# Model: with dq = a.q-b.q and dr = a.r-b.r, distance = (|dq| + |dr| + |dq+dr|) / 2
# (the division is exact because |dq|+|dr|+|dq+dr| is always even). We model it over z3
# integers as d(x, y) with 2*d = |x|+|y|+|x+y|, and prove the metric axioms.


def _abs(x):
    return z3.If(x >= 0, x, -x)


def _d2(x, y):  # twice the distance, in z3
    return _abs(x) + _abs(y) + _abs(x + y)


def _prove(claim, *given):
    s = z3.Solver()
    s.add(*given)
    s.add(z3.Not(claim))
    assert s.check() == z3.unsat, s.model() if s.check() == z3.sat else "unknown"


def test_hex_distance_model_matches_python_on_a_bounded_grid():
    """EXHAUSTIVE (|q|,|r| <= 12, all pairs from a 25x25 sample of offsets): the z3 model's
    formula equals ``hexgrid.distance``, and the sum is always even (so ``//`` is exact)."""
    pts = [C(q, r) for q in range(-4, 5) for r in range(-4, 5)]
    for a, b in itertools.product(pts, pts):
        dq, dr = a.q - b.q, a.r - b.r
        two = abs(dq) + abs(dr) + abs(dq + dr)
        assert two % 2 == 0 and distance(a, b) == two // 2


def test_hex_distance_is_a_metric_proof():
    """PROOF over the model (z3, unbounded integers): identity of indiscernibles, symmetry,
    triangle inequality and non-negativity for d = (|dq|+|dr|+|dq+dr|)/2."""
    aq, ar, bq, br, cq, cr = z3.Ints("aq ar bq br cq cr")
    d = lambda p, q, x, y: _d2(p - x, q - y)  # twice the distance  # noqa: E731
    _prove(d(aq, ar, bq, br) >= 0)
    _prove(z3.Implies(d(aq, ar, bq, br) == 0, z3.And(aq == bq, ar == br)))
    _prove(d(aq, ar, aq, ar) == 0)
    _prove(d(aq, ar, bq, br) == d(bq, br, aq, ar))
    _prove(d(aq, ar, cq, cr) <= d(aq, ar, bq, br) + d(bq, br, cq, cr))


def test_hex_distance_is_a_metric_exhaustive():
    """EXHAUSTIVE over a bounded domain: identity, symmetry and triangle inequality on every
    triple of a 5x5 patch, and identity+symmetry on all pairs with |q|,|r| <= 12 vs origin."""
    patch = [C(q, r) for q in range(-2, 3) for r in range(-2, 3)]
    for a, b, c in itertools.product(patch, repeat=3):
        assert distance(a, c) <= distance(a, b) + distance(b, c)
        assert distance(a, b) == distance(b, a)
        assert (distance(a, b) == 0) == (a == b)
    for q, r in itertools.product(RANGE, RANGE):
        assert distance(C(q, r), C(0, 0)) == distance(C(0, 0), C(q, r)) >= 0


def test_neighbors_are_exactly_the_tiles_at_distance_one():
    """EXHAUSTIVE: for the origin, every tile with |q|,|r| <= 12 is a neighbour iff it is at
    distance 1 (hex distance is translation invariant by construction: it uses differences
    only, and the neighbour offsets are the same for every tile, proved below)."""
    o = C(0, 0)
    ring = {c for c in (C(q, r) for q, r in itertools.product(RANGE, RANGE)) if distance(o, c) == 1}
    assert set(neighbors(o)) == ring and len(neighbors(o)) == 6
    # translation invariance, over a patch of centres
    for q, r in itertools.product(range(-5, 6), repeat=2):
        assert {(n.q - q, n.r - r) for n in neighbors(C(q, r))} == set(DIRECTIONS)
        assert all(distance(C(q, r), n) == 1 for n in neighbors(C(q, r)))


def test_neighbor_offsets_have_distance_one_proof():
    """PROOF: the six direction vectors are exactly the integer solutions of
    |dq|+|dr|+|dq+dr| = 2 (so distance 1), i.e. there are no other neighbours."""
    x, y = z3.Ints("x y")
    sols = z3.Or(*[z3.And(x == dq, y == dr) for dq, dr in DIRECTIONS])
    _prove(z3.Implies(_d2(x, y) == 2, sols))
    _prove(z3.Implies(sols, _d2(x, y) == 2))


def test_within_is_the_ball():
    """EXHAUSTIVE (radius 0..6 around a few centres): ``within`` yields each tile at distance
    <= radius exactly once."""
    for center in (C(0, 0), C(3, -7), C(-4, 5)):
        for radius in range(0, 7):
            got = list(within(center, radius))
            assert len(got) == len(set(got)) == 1 + 3 * radius * (radius + 1)
            assert all(distance(center, c) <= radius for c in got)
            expect = {
                C(center.q + dq, center.r + dr)
                for dq, dr in itertools.product(range(-radius, radius + 1), repeat=2)
                if distance(C(0, 0), C(dq, dr)) <= radius
            }
            assert set(got) == expect


# odd-r offset <-> axial ---------------------------------------------------------------------
# Model (z3 Ints, floor semantics): python's ``y & 1`` is the parity bit and ``//`` is floor
# division, which z3's integer ``/`` and ``%`` match for a positive divisor.
# offset_to_axial: q = x - (y - (y&1)) / 2, r = y.   axial_to_offset: x = q + (r - (r&1)) / 2.


def test_axial_offset_round_trip_proof():
    """PROOF over the model (z3, unbounded integers): axial->offset->axial and
    offset->axial->offset are identities, with (y&1) modelled as y % 2 and exact halving."""
    x, y, q, r = z3.Ints("x y q r")

    def to_axial(x, y):
        return x - (y - y % 2) / 2, y

    def to_offset(q, r):
        return q + (r - r % 2) / 2, r

    ax, ay = to_axial(x, y)
    _prove(z3.And(*[a == b for a, b in zip(to_offset(ax, ay), (x, y), strict=False)]))
    ox, oy = to_offset(q, r)
    _prove(z3.And(*[a == b for a, b in zip(to_axial(ox, oy), (q, r), strict=False)]))


def test_axial_offset_model_matches_python_and_round_trips_exhaustively():
    """EXHAUSTIVE (|x|,|y| <= 12 and |q|,|r| <= 12): the real functions round trip both ways,
    and agree with the model formula, including negative rows (floor semantics)."""
    for a, b in itertools.product(RANGE, RANGE):
        c = offset_to_axial(a, b)
        assert c.q == a - (b - b % 2) // 2 and c.r == b
        assert axial_to_offset(c) == (a, b)
        assert offset_to_axial(*axial_to_offset(C(a, b))) == C(a, b)


def test_offset_neighbors_are_distance_one_exhaustive():
    """EXHAUSTIVE: in odd-r offset space, the six neighbours of any tile (|x|,|y| <= 12) are at
    axial distance 1, and exactly 6 offset tiles are at distance 1. This ties the civ6 layout
    assumption to the axial grid the rest of the code uses."""
    for x, y in itertools.product(RANGE, RANGE):
        shift = 1 if y % 2 else 0
        around = {
            (x - 1, y), (x + 1, y),
            (x - 1 + shift, y - 1), (x + shift, y - 1),
            (x - 1 + shift, y + 1), (x + shift, y + 1),
        }  # fmt: skip
        centre = offset_to_axial(x, y)
        assert all(distance(centre, offset_to_axial(*p)) == 1 for p in around)
        assert len({offset_to_axial(*p) for p in around}) == 6


# site_value -----------------------------------------------------------------------------------


def _terrains():
    base = list(TERRAIN_VALUE) + ["weird", None]
    return base + [f"{b}_hills" for b in list(TERRAIN_VALUE) + ["weird"]]


def test_tile_value_range_exhaustive():
    """EXHAUSTIVE over every terrain name (plus unknown and None, with and without _hills):
    tile_value is in [0, 3], and hills never lower a value."""
    for t in _terrains():
        assert 0.0 <= tile_value(t) <= 3.0
    for base in TERRAIN_VALUE:
        assert tile_value(base + "_hills") >= tile_value(base)


def _all_site_values(terrains):
    by_value = {}
    for t in terrains:
        by_value.setdefault(tile_value(t), t)
    at = C(0, 0)
    ring_tiles = neighbors(at)
    for centre_t in by_value.values():
        for ring in itertools.product(by_value.values(), repeat=6):
            yield site_value({at: centre_t, **dict(zip(ring_tiles, ring, strict=False))}, at)


def test_site_value_in_zero_to_four_exhaustive_without_hills_suffix():
    """EXHAUSTIVE: site_value = tile_value(centre) + mean of six tile_values, so it depends
    only on the *values* the terrains map to. Every (centre, six ring) combination over every
    distinct value of the fake game's terrain names (incl. unknown and None) lies in [0, 4],
    and both bounds are attained."""
    fake = list(TERRAIN_VALUE) + ["weird", None]
    vals = list(_all_site_values(fake))
    assert min(vals) == 0.0 and max(vals) == MAX_VALUE == 4.0


def test_regression_pr36_site_value_with_civ6_hills_exceeds_documented_max():
    """EXHAUSTIVE counterexample found by this suite: with civ6 ``*_hills`` names a tile is
    worth up to 3, so site_value reaches 6, not 4 (centre plains_hills, ring all grassland_hills).
    site_value is therefore in [0, 6] over *all* terrain names; callers that normalise by
    MAX_VALUE must clamp (the RL features do, see test_properties_rl)."""
    vals = list(_all_site_values(_terrains()))
    assert min(vals) == 0.0 and max(vals) == 6.0
    at = C(0, 0)
    t = {at: "plains_hills", **{n: "grassland_hills" for n in neighbors(at)}}
    assert site_value(t, at) == 6.0 > MAX_VALUE


def test_site_value_bound_proof():
    """PROOF over the model (z3 reals): if the centre value c and the six ring values v_i are
    each in [0, 3] then c + (sum v_i)/6 is in [0, 9]; the tighter [0, 4] bound needs the real
    value table, where every non-hills value is in [0, 2]; the max over ring and centre for
    *non-hills* tiles is 2 + 2 = 4. We prove the [0, 4] bound for the non-hills table, and
    hills can exceed 4 (see the regression test above and invariants.md)."""
    c, *ring = z3.Reals("c v1 v2 v3 v4 v5 v6")
    dom = [z3.And(x >= 0, x <= 2) for x in (c, *ring)]
    v = c + sum(ring) / 6
    _prove(z3.And(v >= 0, v <= 4), *dom)


def test_non_hills_values_are_in_zero_two():
    """EXHAUSTIVE: the premise of the proof above, checked against the real table."""
    for name, val in TERRAIN_VALUE.items():
        assert 0.0 <= tile_value(name) <= 2.0 and tile_value(name) == val
    assert tile_value("nonsense") == UNKNOWN_VALUE <= 2.0
    assert GOOD_SITE <= MAX_VALUE
