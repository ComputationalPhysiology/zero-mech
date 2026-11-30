# Ventricles and thick walls

Three ways to turn a wall material into a cavity pressure, all for any `zero_mech.Model`:

| Class | Geometry | What it is | Cost |
|---|---|---|---|
| `SphericalVentricle` | one ventricle, the wall of a sphere | the one-fibre model (Arts et al. 1991): one stretch for the whole wall | construction 0.1 s, a pressure 1 µs |
| `TriSeg` | LV and RV sharing the septum | Lumens et al. (2009): three spherical caps meeting in a junction, solved for its balance | construction 2 s, a solve 0.05 ms from a nearby guess |
| `ThickSphere`, `ThickCylinder` | a thick sphere; a tube in plane strain | the exact solution of the 3D problem, by quadrature through the wall | construction under 0.1 s |
<!-- verified: basics.py: SphericalVentricle(HolzapfelOgden) constructed in 0.07 s, 0.9 µs per scalar pressure call, 1e5 volumes in 9.9 ms; TriSeg(HolzapfelOgden) 2.1 s, first solve 0.3 ms, warm solve 0.05 ms; ThickSphere() 0.07 s, ThickCylinder() 0.01 s, ThickCylinder(HolzapfelOgden + StretchActiveStress) 0.09 s -->

Common to all: the wall is incompressible, the pressure comes out in the unit of the material
parameters (kPa for the defaults; × 7.50062 for mmHg), volumes are in any unit shared by every
volume argument (mL in the examples), and `parameters={"a_f": ...}` overrides the model's
defaults by name or by symbol. A name that is not a parameter of the model raises `KeyError`.
Give the model **no active part**: a ventricle's active tension is an argument of its methods
(below), and a `Model(active=ActiveStress())` wall warns and enters differently.

## SphericalVentricle

```python
import numpy as np
import zero_mech

kPa_to_mmHg = 7.50062
model = zero_mech.Model(material=zero_mech.material.HolzapfelOgden())
soft = {"a": 0.3, "b": 5.0, "a_f": 1.0, "b_f": 4.0, "a_s": 0.0, "a_fs": 0.0}  # kPa, illustrative
lv = zero_mech.SphericalVentricle(model, V0=50.0, Vw=150.0, parameters=soft)  # mL
V = np.array([80.0, 100.0, 120.0, 140.0])
print(lv.pressure(V) * kPa_to_mmHg)  # passive: 2.8, 6.0, 12.3, 25.6 mmHg
print(lv.pressure(120.0, Ta=60.0) * kPa_to_mmHg)  # 144.7 mmHg with 60 kPa of active tension
print(lv.stretch(120.0))  # fibre stretch 1.193
```

- **Always give `V0` and `Vw`**, by keyword: zero-mech 0.3.0 defaults them to 1 and 1; after
  0.3.0 they are required. `SphericalVentricle.from_radius(R0, h0, ...)` takes the unloaded inner
  radius and wall thickness instead.
- `pressure(V, Ta=0.0, parameters=None)` and `stiffness(V, Ta, ...)` (dp/dV) take scalars or
  arrays. `Ta` is a **Cauchy stress along the fibres**; the active part of the pressure is
  `Ta / (1 + 3 V / Vw)` (`active_pressure(V, Ta)`). Convert a tension from another model first
  ([electromechanics.md](electromechanics.md)).
- `stretch(V)`, `dstretch_dV(V)` and `volume(stretch)` give the fibre stretch λ, one at `V0`:
  what a cell or sarcomere model needs (its stretch rate is `dstretch_dV(V) * dV/dt`).
- `pressure_expr`, `stiffness_expr` and `stretch_expr` are the sympy expressions (symbols `V`,
  `T_a` and the model's), for another solver or code generation. `parameters` lists the values
  the pressure depends on.
- Below `V0` the wall is compressed and the pressure negative.
<!-- verified: the block above prints [2.82 6.01 12.29 25.57], 144.65, 1.1935; SphericalVentricle() has V0 = Vw = 1.0 on 0.3.0 and raises TypeError after; the warning for Model(active=ActiveStress()) is a UserWarning (basics.py); KeyError for parameters={"a_ff": 1} -->

## TriSeg

```python
triseg = zero_mech.TriSeg(model, parameters=soft)  # Vw (75, 40, 30) mL, Am_ref (68, 38, 85) cm²
state = triseg.solve(V_LV=120.0, V_RV=130.0)
print(state.p_LV * kPa_to_mmHg, state.p_RV * kPa_to_mmHg)  # 14.2 and 9.2 mmHg
print(state.stretch)  # LW, SW, RW: 1.224, 1.184, 1.266
state = triseg.solve(120.0, 130.0, Ta=(40.0, 40.0, 20.0), guess=state.guess)  # 95.9 and 19.1
```

- `TriSeg(model, Vw=(LW, SW, RW), Am_ref=(LW, SW, RW))`: wall volumes and the midwall areas at
  which the fibres are unstretched; lengths, areas and volumes in one unit (cm, cm², mL). The
  defaults are Lumens et al.'s starting values, with the areas scaled to sarcomeres slack at
  1.85 µm.
- `solve(V_LV, V_RV, Ta=0.0, Ka=0.0, stretch_ref=1.0, guess=None, ...)` returns a `TriSegState`:
  `p_LV`, `p_RV`, `ym` (radius of the junction circle), and per wall (LW, SW, RW) `xm`, `stretch`,
  `Am` (midwall area), `Cm` (curvature), `Tm` (tension, force per length), plus `residual`,
  `iterations` and `guess`. `pressures(V_LV, V_RV, Ta, ...)` returns the two pressures. It raises
  `RuntimeError` if it does not converge.
- **The septum's position** is `xm[1]` and its curvature `Cm[1]`, in cm and 1/cm for volumes in mL.
  Both are signed along the axis from the LV to the RV: positive when the septum bulges into the
  RV (the normal state, `p_LV` above `p_RV`), zero when flat, negative when the RV pushes it into
  the LV (pressure overload). The left free wall is negative, the right positive.
- `Ta`, `Ka` and `stretch_ref` are one value or one per wall. The active tension of a wall at
  stretch λ is `Ta + Ka (λ - stretch_ref)`, a Cauchy stress.
- **An active tension needs `Ka`.** A wall that shortens pulls harder at the same stress, so with a
  tension that does not fall with shortening inside the solve, one wall collapses. Pass the
  tension model's stiffness (`examples/ventricle/triseg.py` uses a spring, `Ka` from the
  activation; a contraction model gives its own, [electromechanics.md](electromechanics.md)).
  With the example's spring evaluated at the previous solve's stretch and passed as `Ta` alone,
  the run fails within the first beat (`ValueError`, negative cavity volumes).
- Pass `guess=state.guess` from the previous solve; the first solve and solves from far away try
  a list of starting points.
- No pericardium: the pressure around the ventricles is zero.
<!-- verified: the block above (after the SphericalVentricle block): 14.19, 9.17; (1.2236, 1.1840, 1.2657); 95.87, 19.13; the septum's signs at (120, 130) and (80, 200) mL (tests/test_ventricle.py::test_septum_sign_convention); triseg.py with Ta = active_stiffness(t) * (previous stretch - 0.8) and no Ka: ValueError "Cavity volumes must be positive, got -143.4 and -1567.2" -->

## Thick walls: exact references

`ThickSphere(model, Ri, Ro, num_points=100)` and `ThickCylinder(model, Ri, Ro, radial_axis=1,
axial_axis=2, ...)` solve the incompressible thick sphere and the tube in plane strain exactly
(radial equilibrium integrated through the wall). Use them to check the one-fibre model, or to
verify a finite element solver on an eighth of a sphere or a quarter of an annulus.

```python
exact = zero_mech.ThickSphere(Ri=1.0, Ro=1.2)  # neo-Hookean, mu 15
one_fibre = zero_mech.SphericalVentricle.from_radius(1.0, 0.2)
V = 2.0 * exact.V0
print(exact.pressure(V), one_fibre.pressure(V))  # 3.06 and 3.33 (unit of mu)
```

- `pressure(V, parameters=None)` and `stiffness(V, ...)`: `V` is the cavity volume, **per unit
  length for the cylinder** (`π r_i²`; a quarter annulus of height H holds a quarter of `π r_i² H`).
  `V0` is the unloaded volume, `R` the quadrature points' reference radii, `stretch(V)` the
  stretch at each of them.
- A parameter can vary through the wall: pass an array shaped like `R`
  (`parameters={"Ta": Ta_through_wall}`), for instance an active tension computed per point.
- The sphere takes **no fibres or active stress in the wall plane** (no direction is tangent to a
  sphere everywhere): `ThickSphere(Model(material=HolzapfelOgden()), ...)` raises `ValueError`.
  Use a material isotropic in the wall plane (neo-Hookean, or Holzapfel–Ogden with `a_f` = `a_s` =
  `a_fs` = 0). The tube takes fibres along its axes, and an active stress along them
  (`StretchActiveStress` in `examples/ventricle/thick_wall.py`).
- The quadrature is at round-off with the default 100 points for a smooth material (10 points
  give the same digits for the sphere above). The module notes that a switch inside the wall
  (`use_heaviside=True` with stretches on both sides of one) makes it converge only
  algebraically: check with more points.

The one-fibre model against the exact sphere (neo-Hookean, `V` from 1 to 3 `V0`): 2.3–4.4 % too
high for `h0/R0` = 0.05, up to 12 % for 0.2 and 0.5. Expect errors of that size from
`SphericalVentricle` for a realistic wall.
<!-- verified: the block above: 3.0571 and 3.3344; num_points 10, 20, 100 equal to 1e-15; ThickSphere(HolzapfelOgden defaults) raises ValueError; basics.py: one-fibre/exact - 1 over V/V0 in (1, 3]: 0.023-0.044 (h0 0.05), 0.076-0.118 (0.2), 0.058-0.117 (0.5); the heaviside statement read in the thick_wall module docstring, not run -->
