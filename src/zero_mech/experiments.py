from dataclasses import dataclass
from typing import Literal
import sympy as sp


from .atoms import Atom


def I1(C: sp.Matrix) -> sp.Expr:
    return sp.trace(C)


def I2(C: sp.Matrix) -> sp.Expr:
    return 0.5 * (I1(C) ** 2 - sp.trace(C**2))


def I3(C: sp.Matrix) -> sp.Expr:
    return C.det()


def I4a(F: sp.Matrix, a: sp.Matrix) -> sp.Expr:
    return a.T @ (F.T @ F) @ a


def I8ab(F: sp.Matrix, a: sp.Matrix, b: sp.Matrix) -> sp.Expr:
    return a.T @ (F.T @ F) @ b


@dataclass(slots=True, frozen=True)
class MechanicalExperiment(Atom):
    F11: sp.Expr = sp.S.One
    F22: sp.Expr = sp.S.One
    F33: sp.Expr = sp.S.One
    F12: sp.Expr = sp.S.Zero
    F13: sp.Expr = sp.S.Zero
    F21: sp.Expr = sp.S.Zero
    F23: sp.Expr = sp.S.Zero
    F31: sp.Expr = sp.S.Zero
    F32: sp.Expr = sp.S.Zero

    @property
    def F(self) -> sp.Matrix:
        return sp.Matrix(
            [
                [self.F11, self.F12, self.F13],
                [self.F21, self.F22, self.F23],
                [self.F31, self.F32, self.F33],
            ]
        )

    @property
    def F_inv(self) -> sp.Matrix:
        return self.F.inv()

    @property
    def J(self) -> sp.Expr:
        return self.F.det()

    @property
    def C(self) -> sp.Matrix:
        return self.F.T * self.F

    @property
    def B(self) -> sp.Matrix:
        return self.F @ self.F.T

    @property
    def E(self) -> sp.Matrix:
        return 0.5 * (self.C - sp.eye(3))

    @property
    def I1(self) -> sp.Expr:
        return sp.trace(self.C)

    @property
    def I2(self) -> sp.Expr:
        return 0.5 * (self.I1**2 - sp.trace(self.C**2))

    @property
    def I3(self) -> sp.Expr:
        return self.C.det()

    def principal_stretches(self) -> list[sp.Expr]:
        return [sp.sqrt(s) for s in self.C.eigenvals(multiple=True)]


def simple_shear(plane: Literal["fs", "sn", "fn", "sf", "ns", "nf"] = "fs") -> MechanicalExperiment:
    """Simple shear by the amount ``gamma`` (symbol ``experiment["gamma"]``).

    The first letter of ``plane`` names the face that moves and the second the
    direction it moves in, with f, s and n the first, second and third axis (the
    fibre, sheet and sheet-normal directions of
    :class:`zero_mech.material.HolzapfelOgden`), as in Holzapfel and Ogden's shear
    tests: ``"fs"`` puts ``gamma`` in ``F[1, 0]``, so the displacement along s grows
    along f. Read the shear stress as the off-diagonal entry of the same two axes,
    ``T[0, 1]`` for ``"fs"``. The deformation is volume preserving, and the shear
    stress does not depend on the pressure ``p``.

    Parameters
    ----------
    plane : str, optional
        One of ``"fs"``, ``"fn"``, ``"sf"``, ``"sn"``, ``"nf"``, ``"ns"``, by
        default ``"fs"``
    """
    gamma = sp.Symbol("gamma", real=True, positive=True)
    if plane == "fs":
        return MechanicalExperiment(F21=gamma)
    elif plane == "fn":
        return MechanicalExperiment(F31=gamma)
    elif plane == "sn":
        return MechanicalExperiment(F32=gamma)
    elif plane == "sf":
        return MechanicalExperiment(F12=gamma)
    elif plane == "nf":
        return MechanicalExperiment(F13=gamma)
    elif plane == "ns":
        return MechanicalExperiment(F23=gamma)
    else:
        raise ValueError(f"plane must be fs, sn, fn, sf, ns, or nf, got {plane}")


def uniaxial_tension(
    axis: int = 0, lmbda=sp.Symbol("λ", real=True, positive=True)
) -> MechanicalExperiment:
    """Stretch ``lmbda`` along ``axis`` with both other directions shortened by
    ``1 / sqrt(lmbda)``, so that the deformation is volume preserving.

    The two lateral stretches are equal, which makes both lateral faces traction
    free only for a material that responds alike in the two lateral directions. With
    an incompressible model the pressure ``p`` can make one lateral stress zero (for
    instance ``P[1, 1] = 0``); the other is then zero as well for a neo-Hookean
    material, or for :class:`zero_mech.material.HolzapfelOgden` with
    ``use_heaviside=True`` stretched along the fibres, but not otherwise:

    - Holzapfel-Ogden with the default ``use_heaviside=False`` resists the lateral
      shortening of its fibres and sheets, so the second lateral face keeps a
      stress and the axial stress is too high (with the default parameters at
      λ = 1.1, 19.50 instead of 19.06 kPa along the fibres, 5.57 instead of
      2.09 kPa along the sheets);
    - a compressible model has no ``p``, so neither lateral face is free.

    For such a model build ``F = diag(λ, λ₂, 1 / (λ λ₂))`` with
    :class:`MechanicalExperiment` (or a sympy matrix), take ``p`` from one lateral
    face and solve for the ``λ₂`` that frees the other.

    Parameters
    ----------
    axis : int, optional
        The direction of the stretch, by default 0 (the fibres)
    lmbda : sp.Symbol, optional
        The stretch, by default a real positive symbol ``λ``. Pass your own, e.g.
        ``sp.Symbol("lmbda", positive=True)``, when the expressions are compiled
        with numba, which does not accept ``λ``.
    """
    F_tension = lmbda
    F_trans = 1.0 / sp.sqrt(lmbda)

    if axis == 0:
        F11 = F_tension
        F22 = F33 = F_trans
    elif axis == 1:
        F22 = F_tension
        F11 = F33 = F_trans
    elif axis == 2:
        F33 = F_tension
        F11 = F22 = F_trans
    else:
        raise ValueError("axis must be 0, 1, or 2")

    return MechanicalExperiment(F11=F11, F22=F22, F33=F33)


def equibiaxial(
    axis: int = 2, lmbda=sp.Symbol("λ", real=True, positive=True)
) -> MechanicalExperiment:
    """Equal stretch in two directions with the third one thinning.

    The deformation of an incompressible sheet, or of the wall of a
    sphere that is inflated: the two in-plane directions are stretched
    by λ and the direction given by ``axis`` (the wall thickness) by
    λ⁻², so that the deformation is volume preserving.

    Parameters
    ----------
    axis : int, optional
        The thinning direction, by default 2
    lmbda : sp.Symbol, optional
        The in-plane stretch
    """
    F_plane = lmbda
    F_thin = 1 / lmbda**2

    if axis == 0:
        F11 = F_thin
        F22 = F33 = F_plane
    elif axis == 1:
        F22 = F_thin
        F11 = F33 = F_plane
    elif axis == 2:
        F33 = F_thin
        F11 = F22 = F_plane
    else:
        raise ValueError("axis must be 0, 1, or 2")

    return MechanicalExperiment(F11=F11, F22=F22, F33=F33)


def full_matrix() -> MechanicalExperiment:
    """Return a MechanicalExperiment with all components
    initialized as symbols.
    """
    F11, F22, F33, F12, F13, F21, F23, F31, F32 = sp.symbols("F11 F22 F33 F12 F13 F21 F23 F31 F32")
    return MechanicalExperiment(
        F11=F11,
        F22=F22,
        F33=F33,
        F12=F12,
        F13=F13,
        F21=F21,
        F23=F23,
        F31=F31,
        F32=F32,
    )
