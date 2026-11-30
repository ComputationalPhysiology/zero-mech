"""The examples' cell model, ToR-ORd and Land composed with gotranx
(examples/electro-mechanics/compose_torord_land.py): the coupling parameters are there,
and the splits hand the variables across that the zeta-split example relies on.

Skips without gotranx and odezoo (the ``examples`` extra), or when odezoo cannot fetch
the two models."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

gotranx = pytest.importorskip("gotranx")
odezoo = pytest.importorskip("odezoo")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "electro-mechanics"))
import compose_torord_land  # noqa: E402


@pytest.fixture(scope="module")
def composed():
    try:
        return compose_torord_land.load()
    except odezoo.FetchError as e:  # pragma: no cover
        pytest.skip(f"odezoo could not fetch the models: {e}")


def test_coupled_model(composed):
    assert composed.num_states == 52
    values = {p.name: float(p.value) for p in composed.parameters}
    assert values["lmbda"] == 1.0 and values["dLambda"] == 0.0
    # The intact-cell Land parameters of the glue, not crossbridge's skinned defaults
    assert values["Tref"] == 120000.0  # Pa
    assert values["ca50_ref"] == 0.805
    assert "Ta" in {x.name for x in composed.intermediates}
    assert not composed.missing_variables


@pytest.mark.parametrize(
    "split, mechanics_states, mechanics_needs, ep_needs",
    [
        ("zeta", {"Zs", "Zw"}, {"S", "W"}, {"Zs", "Zw"}),
        ("cai", {"B", "CaTRPN", "S", "W", "Zs", "Zw"}, {"cai"}, {"J_TRPN"}),
    ],
)
def test_splits(composed, split, mechanics_states, mechanics_needs, ep_needs):
    ode = composed.split("mechanics", **compose_torord_land.SPLITS[split])
    mechanics = ode.get_component("mechanics")
    ep = ode - mechanics
    assert {s.name for s in mechanics.states} == mechanics_states
    assert set(mechanics.to_ode().missing_variables) == mechanics_needs
    assert set(ep.missing_variables) == ep_needs
    assert ep.num_states + len(mechanics_states) == composed.num_states
    # The stretch reaches both parts; its rate only the distortion states
    assert "lmbda" in {p.name for p in mechanics.parameters}
    assert "dLambda" in {p.name for p in mechanics.parameters}
