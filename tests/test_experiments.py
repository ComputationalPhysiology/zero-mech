import itertools as it
import sympy as sp

import pytest
import zero_mech


def equal(a, b):
    return sp.simplify(a - b) == 0


@pytest.mark.parametrize("axis", range(3))
def test_uniaxial_tension(axis):
    xx = axis
    yy = (axis + 1) % 3
    zz = (axis + 2) % 3

    experiment = zero_mech.experiments.uniaxial_tension(axis=axis)
    mat = zero_mech.material.NeoHookean()
    comp = zero_mech.compressibility.Incompressible()
    act = zero_mech.active.Passive()
    model = zero_mech.Model(material=mat, compressibility=comp, active=act)

    lmbda = experiment["λ"]

    principal_stretches = experiment.principal_stretches()
    assert len(principal_stretches) == 3
    assert equal(principal_stretches[xx], lmbda)
    assert equal(principal_stretches[yy], 1 / sp.sqrt(lmbda))
    assert equal(principal_stretches[zz], 1 / sp.sqrt(lmbda))

    mu = model["mu"]
    p = model["p"]

    P = model.first_piola_kirchhoff(experiment.F)

    assert equal(P[xx, xx], lmbda * mu + p / lmbda)
    assert equal(P[yy, yy], sp.sqrt(lmbda) * p + mu / sp.sqrt(lmbda))
    assert equal(P[zz, zz], sp.sqrt(lmbda) * p + mu / sp.sqrt(lmbda))
    for i, j in ((x, y) for (x, y) in it.product(range(3), repeat=2) if x != y):
        assert sp.Eq(P[i, j], 0)

    T = model.cauchy_stress(experiment.F)
    assert equal(T[xx, xx], lmbda * P[xx, xx])
    assert equal(T[yy, yy], P[yy, yy] / sp.sqrt(lmbda))
    assert equal(T[zz, zz], P[zz, zz] / sp.sqrt(lmbda))
    for i, j in ((x, y) for (x, y) in it.product(range(3), repeat=2) if x != y):
        assert sp.Eq(T[i, j], 0)

    S = model.second_piola_kirchhoff(experiment.F)
    assert equal(S[xx, xx], P[xx, xx] / lmbda)
    assert equal(S[yy, yy], P[yy, yy] * sp.sqrt(lmbda))
    assert equal(S[zz, zz], P[zz, zz] * sp.sqrt(lmbda))
    for i, j in ((x, y) for (x, y) in it.product(range(3), repeat=2) if x != y):
        assert sp.Eq(S[i, j], 0)


@pytest.mark.parametrize("axis", range(3))
def test_active_uniaxial_tension(axis):
    xx = axis
    yy = (axis + 1) % 3
    zz = (axis + 2) % 3

    f0 = sp.Matrix([0, 0, 0])
    f0[axis] = 1

    experiment = zero_mech.experiments.uniaxial_tension(axis=axis)
    mat = zero_mech.material.NeoHookean()
    comp = zero_mech.compressibility.Incompressible()
    act = zero_mech.active.ActiveStress(f0=f0)
    model = zero_mech.Model(material=mat, compressibility=comp, active=act)

    lmbda = experiment["λ"]

    principal_stretches = experiment.principal_stretches()
    assert len(principal_stretches) == 3
    assert equal(principal_stretches[xx], lmbda)
    assert equal(principal_stretches[yy], 1 / sp.sqrt(lmbda))
    assert equal(principal_stretches[zz], 1 / sp.sqrt(lmbda))

    mu = model["mu"]
    Ta = model["Ta"]
    p = model["p"]

    P = model.first_piola_kirchhoff(experiment.F)
    assert equal(P[xx, xx], Ta * lmbda + lmbda * mu + p / lmbda)
    assert equal(P[yy, yy], sp.sqrt(lmbda) * p + mu / sp.sqrt(lmbda))
    assert equal(P[zz, zz], sp.sqrt(lmbda) * p + mu / sp.sqrt(lmbda))
    for i, j in ((x, y) for (x, y) in it.product(range(3), repeat=2) if x != y):
        assert sp.Eq(P[i, j], 0)

    T = model.cauchy_stress(experiment.F)
    assert equal(T[xx, xx], lmbda * P[xx, xx])
    assert equal(T[yy, yy], P[yy, yy] / sp.sqrt(lmbda))
    assert equal(T[zz, zz], P[zz, zz] / sp.sqrt(lmbda))
    for i, j in ((x, y) for (x, y) in it.product(range(3), repeat=2) if x != y):
        assert sp.Eq(T[i, j], 0)

    S = model.second_piola_kirchhoff(experiment.F)
    assert equal(S[xx, xx], P[xx, xx] / lmbda)
    assert equal(S[yy, yy], P[yy, yy] * sp.sqrt(lmbda))
    assert equal(S[zz, zz], P[zz, zz] * sp.sqrt(lmbda))
    for i, j in ((x, y) for (x, y) in it.product(range(3), repeat=2) if x != y):
        assert sp.Eq(S[i, j], 0)


def test_active_stress_is_the_second_piola_kirchhoff_stress_along_the_fibre():
    F = zero_mech.experiments.full_matrix().F
    f0 = sp.Matrix([1, 0, 0])
    act = zero_mech.active.ActiveStress(f0=f0)
    P = sp.Matrix(3, 3, lambda i, j: sp.diff(act.strain_energy(F), F[i, j]))
    S = sp.simplify(F.inv() @ P)
    assert sp.simplify(S - act.Ta * f0 @ f0.T) == sp.zeros(3, 3)
    assert act.str() == "Ta / 2 * (I4f - 1)"


def test_stretch_active_stress_is_a_nominal_stress_along_the_fibre():
    F = zero_mech.experiments.full_matrix().F
    f0 = sp.Matrix([1, 0, 0])
    act = zero_mech.StretchActiveStress(f0=f0)
    P = sp.Matrix(3, 3, lambda i, j: sp.diff(act.strain_energy(F), F[i, j]))
    S = sp.simplify(F.inv() @ P)
    I4f = (F @ f0).dot(F @ f0)
    assert sp.simplify(S - act.Ta / sp.sqrt(I4f) * f0 @ f0.T) == sp.zeros(3, 3)
    assert act.str() == "Ta * (sqrt(I4f) - 1)"


@pytest.mark.parametrize("axis", range(3))
def test_stretch_active_stress_in_uniaxial_tension(axis):
    # The force per reference area along the fibre is Ta at any stretch, smaller than that of
    # ActiveStress by a factor of the stretch
    f0 = sp.Matrix([0, 0, 0])
    f0[axis] = 1
    experiment = zero_mech.experiments.uniaxial_tension(axis=axis)
    lmbda = experiment["λ"]
    stretch = zero_mech.Model(active=zero_mech.StretchActiveStress(f0=f0))
    invariant = zero_mech.Model(active=zero_mech.ActiveStress(f0=f0))
    P_stretch = stretch.first_piola_kirchhoff(experiment.F)
    P_invariant = invariant.first_piola_kirchhoff(experiment.F)
    passive = zero_mech.Model().first_piola_kirchhoff(experiment.F)
    Ta = stretch["Ta"]
    assert equal(P_stretch[axis, axis] - passive[axis, axis], Ta)
    assert equal(P_invariant[axis, axis] - passive[axis, axis], Ta * lmbda)
    for i in set(range(3)) - {axis}:
        assert equal(P_stretch[i, i], passive[i, i])


@pytest.mark.parametrize("plane", ["fs", "fn", "sf", "sn", "nf", "ns"])
def test_simple_shear_amount_is_real_and_positive(plane):
    gamma = zero_mech.experiments.simple_shear(plane)["gamma"]
    assert gamma.is_real and gamma.is_positive


def _lateral_stresses(material, axis, lmbda=1.1):
    """Cauchy stresses of uniaxial_tension along ``axis`` with p freeing the first
    lateral face: (the second lateral stress, the axial stress)."""
    model = zero_mech.Model(material=material)
    exp = zero_mech.experiments.uniaxial_tension(axis=axis)
    T = model.cauchy_stress(exp.F).subs(material.default_parameters()).subs(exp["λ"], lmbda)
    first, second = (i for i in range(3) if i != axis)
    p = sp.solve(T[first, first], model["p"])[0]
    return float(T[second, second].subs(model["p"], p)), float(T[axis, axis].subs(model["p"], p))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_uniaxial_tension_is_traction_free_for_neo_hookean(axis):
    side, axial = _lateral_stresses(zero_mech.material.NeoHookean(), axis)
    assert side == pytest.approx(0.0, abs=1e-12)
    assert axial == pytest.approx(15.0 * (1.1**2 - 1 / 1.1))


def test_uniaxial_tension_is_traction_free_along_switched_off_fibres():
    side, _ = _lateral_stresses(zero_mech.material.HolzapfelOgden(use_heaviside=True), 0)
    assert side == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("axis, side_stress, axial_stress", [(0, 0.450, 19.504), (1, 3.486, 5.567)])
def test_uniaxial_tension_leaves_a_lateral_stress_with_holzapfel_ogden(
    axis, side_stress, axial_stress
):
    """The documented limitation: with compressed fibres and sheets resisting
    (use_heaviside=False), equal lateral stretches leave the second lateral face loaded
    and overstate the axial stress (19.06 and 2.09 kPa with free lateral stretches)."""
    side, axial = _lateral_stresses(zero_mech.material.HolzapfelOgden(), axis)
    assert side == pytest.approx(side_stress, abs=1e-3)
    assert axial == pytest.approx(axial_stress, abs=1e-3)
