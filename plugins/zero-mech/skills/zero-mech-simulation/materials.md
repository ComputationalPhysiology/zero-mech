# Material laws, experiments and stresses

Everything here is symbolic: a `Model` turns a deformation gradient `F` (a sympy matrix) into a
strain energy and stresses as sympy expressions. Numbers come in at the end, by substituting
parameter values or, for anything evaluated more than a few times, through `sympy.lambdify`.

## The model

`zero_mech.Model(material, compressibility, active)` adds three strain energies:

| Part | Classes | Parameters (defaults) |
|---|---|---|
| `material` | `material.NeoHookean` (default), `material.HolzapfelOgden` | `mu` (15); `a`, `b`, `a_f`, `b_f`, `a_s`, `b_s`, `a_fs`, `b_fs` (0.059, 8.023, 18.472, 16.026, 2.481, 11.120, 0.216, 11.436) |
| `compressibility` | `compressibility.Incompressible` (default), `compressibility.Compressible1` | `p` (the Lagrange multiplier, no default); `κ` (1e3) |
| `active` | `active.Passive` (default), `ActiveStress`, `StretchActiveStress` | `Ta` (0) |

- **Units are the parameters' units.** The defaults are in kPa, so stresses come out in kPa.
  Nothing is converted; say which unit you use.
- `default_parameters()` returns a dict keyed by **sympy symbols**, not strings. For `subs` and
  `lambdify` use the symbols: `material.default_parameters()`, or `model["a_f"]` (a model, an
  experiment or a material looks its symbols up by name; `"p" in model` asks whether there is
  one). The ventricles take parameters by name or by symbol.
- **HolzapfelOgden** has fibres along `f0` and sheets along `s0` (default the first and second
  axes; pass `f0=sp.Matrix([...])` to turn them). Its defaults are Holzapfel and Ogden's fit to
  shear tests on excised tissue: far too stiff for a filling ventricle (936 mmHg at 120 mL in the
  spherical ventricle of [ventricles.md](ventricles.md), against 12 mmHg with the examples' set
  `{"a": 0.3, "b": 5.0, "a_f": 1.0, "b_f": 4.0, "a_s": 0.0, "a_fs": 0.0}`). An exponent `b_*`
  of zero gives the term's linear limit, so fenicsx-pulse's transversely isotropic set (`b_s` =
  `a_s` = 0) can be used as it is. `use_heaviside=True` switches the fibre and sheet terms off in
  compression (off by default; see Experiments below).
- **Compressible1** splits the energy into a deviatoric part (the material, evaluated at
  `J^(-1/3) F`) and `κ/2 (J - 1)^2`; it has no `p`.
- `Class.str()` prints the strain energy in words (`zero_mech.material.HolzapfelOgden.str()`);
  `NeoHookean.str()` writes `μ` for the parameter named `mu`.
<!-- verified: default_parameters() of each class printed (keys are sympy.Symbol); Model().variables() has mu and p, Model(compressibility=Compressible1()) has mu and κ; the ventricle pressures in basics.py: SphericalVentricle(HolzapfelOgden, V0 50, Vw 150) at 120 mL: defaults 936.3 mmHg, the examples' set 12.3 mmHg; B_ZERO and expm1_div read in material.py -->

## Active stress: two conventions

Both put a tension `Ta` along `f0`, and differ by a factor of the fibre stretch λ:

| Class | Energy | 2nd Piola–Kirchhoff | Force per reference area | Cauchy | fenicsx-pulse |
|---|---|---|---|---|---|
| `ActiveStress` | `Ta/2 (I4f - 1)` | `Ta` | `Ta λ` | `Ta λ²/J` | `formulation="invariant"` (default) |
| `StretchActiveStress` | `Ta (λ - 1)` | `Ta/λ` | `Ta` | `Ta λ/J` | `formulation="stretch"` |

The same `Ta` therefore contracts a fibre by different amounts: a free neo-Hookean fibre (`mu` 15
kPa) with `Ta` = 10 kPa shortens to λ = 0.843 with `ActiveStress` and 0.820 with
`StretchActiveStress`. Match the convention a tension model was calibrated in
([electromechanics.md](electromechanics.md)). `active.ActiveStrain` is not usable in a `Model`
(it has no strain energy; `Model` raises `AttributeError`).
<!-- verified: materials.py: free contraction (P11 = 0 with p from P22 = 0) at Ta 10, mu 15: 0.8434 and 0.8201; Model(active=ActiveStrain()).first_piola_kirchhoff(...) raises AttributeError; the stress measures from the docstrings in active.py; pulse's ActiveStressFormulation.invariant / .stretch in fenicsx-pulse src/pulse/active_stress.py -->

## Experiments

`zero_mech.experiments` builds deformation gradients:

- `uniaxial_tension(axis=0, lmbda=...)`: λ along `axis`, `1/sqrt(λ)` across (volume preserving).
- `equibiaxial(axis=2, lmbda=...)`: λ in the plane, `1/λ²` along `axis` (the wall of an inflated
  sphere, and the kinematics of the ventricles).
- `simple_shear(plane="fs")`: amount `gamma`; `plane` is one of `"fs"`, `"fn"`, `"sf"`, `"sn"`,
  `"nf"`, `"ns"` (first letter the face, second the direction, f/s/n the first/second/third axis).
- `full_matrix()`: every entry a symbol, for the general expression; `MechanicalExperiment(F11=...,
  F21=...)` for any other `F`.

Each has `.F`, `.C`, `.B`, `.E`, `.J`, invariants, and its symbol by name (`experiment["λ"]`,
`experiment["gamma"]`). Pass your own `lmbda=sp.Symbol("lmbda", positive=True)` when the code
will be compiled (numba does not take `λ`, as the package's `optimized.py` example notes).

The kinematics are fixed and volume preserving, with **equal stretches on both lateral sides**
of `uniaxial_tension`. That is traction-free only for a material that is isotropic across the
loading axis. With an incompressible model, `p` removes the stress on one side
(`P[1, 1] = 0`); the other side is then free only if the material treats both sides alike:

- a neo-Hookean wall, or Holzapfel–Ogden with `use_heaviside=True` stretched along the fibres:
  equal sides are right;
- Holzapfel–Ogden with the default `use_heaviside=False`: the compressed fibre and sheet terms
  resist the lateral shortening, so the second side keeps a stress (0.45 kPa when stretched along
  the fibres at λ 1.1, 3.5 kPa along the sheets) and the axial stress is too high (19.50 instead
  of 19.06 kPa along the fibres, 5.57 instead of 2.09 along the sheets);
- a compressible model (no `p`): neither side is free (`Compressible1` neo-Hookean at λ 1.1: -1.5
  kPa laterally against 3.0 along the axis).

Let the lateral stretches differ and solve for them, as in the block below.

**Whether the fibres resist compression** (`use_heaviside`) is a modelling choice, and it matters
whenever the load shortens the fibres or sheets: stretched along the sheet normal at λ 1.1, the
default Holzapfel–Ogden wall gives 0.87 kPa with the switch off and 0.02 kPa with it on. Ask, and
say which you chose; it does not change simple shear, where no material line shortens.
<!-- verified: uniax_free.py: Holzapfel-Ogden defaults at λ 1.1, p from one side, the other side's stress with equal sides / the axial stress with equal and with free sides: f 0.450, 19.504, 19.062; s 3.486, 5.567, 2.089; n 3.036, 3.508, 0.868; with use_heaviside=True the free sides equal 1/sqrt(λ) and f 19.054, s 2.081, n 0.022; materials.py: Compressible1 + NeoHookean at 1.1: T11 3.009, T22 -1.505 kPa -->

## Stresses, and getting numbers

`model.strain_energy(F)`, `model.first_piola_kirchhoff(F)`, `model.second_piola_kirchhoff(F)`
and `model.cauchy_stress(F)` return sympy expressions, for any sympy `F`. A traction-free
uniaxial test, with the lateral stretches free to differ:

```python
import sympy as sp
import zero_mech
from scipy.optimize import brentq

lam, lam2 = sp.symbols("lam lam2", positive=True)
F = sp.diag(lam, lam2, 1 / (lam * lam2))  # λ along the fibres (axis 0); incompressible
for material in (zero_mech.material.NeoHookean(), zero_mech.material.HolzapfelOgden()):
    model = zero_mech.Model(material=material)  # incompressible, passive
    params = material.default_parameters()  # {symbol: value}, kPa
    T = model.cauchy_stress(F).subs(params)
    p_free = sp.solve(T[1, 1], model["p"])[0]  # second side traction-free
    side = sp.lambdify((lam, lam2), T[2, 2].subs(model["p"], p_free))  # third side
    axial = sp.lambdify((lam, lam2), T[0, 0].subs(model["p"], p_free))
    lam2_free = brentq(lambda x: side(1.1, x), 0.5, 1.5)  # the third side traction-free too
    print(type(material).__name__, axial(1.1, lam2_free), lam2_free)  # kPa at λ = 1.1
```

This prints 4.51 kPa for the neo-Hookean (`mu (λ² - 1/λ)`, with `lam2` = `1/sqrt(λ)` = 0.954)
and 19.06 kPa for the Holzapfel–Ogden defaults (`lam2` 0.999: the fibres barely let the sheet
direction shorten). Loop over λ for a curve, starting each root search near the last `lam2`. A
lambdified function takes microseconds and accepts arrays; `subs` takes about 1.5 ms a point, so
lambdify anything in a loop, a root search or a time step.
<!-- verified: the block above prints 4.5136 0.9535 and 19.0621 0.9987; materials.py: 20 points by subs 0.03 s, lambdify and evaluate 0.002 s -->

**Simple shear.** `simple_shear("fs")` puts `gamma` in `F[1, 0]` (the s-component of the
displacement grows along f); read the off-diagonal Cauchy stress of the same two axes
(`T[0, 1]`, which equals `T[1, 0]`). It does not depend on `p` (the pressure adds `p I`), so no
constraint is needed. With the Holzapfel–Ogden defaults at `gamma` 0.5 the shear stresses order as
fs 14.7 > fn 12.8 > sf 3.3 > sn 1.5 > nf = ns 0.2 kPa, the pattern of Holzapfel and Ogden's
Figure 7 that `examples/shear.py` reproduces. A neo-Hookean gives `mu gamma` in every mode.
<!-- verified: materials.py: T_ij at gamma 0.5 with p = 0 and p = 7 identical for all six planes: fs 14.677, fn 12.793, sf 3.346, sn 1.462, nf 0.219, ns 0.219; simple_shear("fs").F has gamma at [1, 0] (experiments.py: F21=gamma); neo-Hookean mu gamma from the scenario run (7.500 at mu 15) -->

**Fitting** one law to another or to data: choose the stress measure (Cauchy, as tests report
force over current area, or nominal), the range, and least squares over evenly spaced points; for
the neo-Hookean the stress is linear in `mu`, so the fit is closed-form. A one-parameter law
cannot follow the exponential fibre curve: fitted to the Holzapfel–Ogden fibre stress over λ 1.0
to 1.15, `mu` comes out at 96.5 kPa with an RMS error of 11.6 kPa (14 % of the stress at 1.15),
and then overstates the shear stiffness three-fold. Report the residual, and check the fitted law
in the loading modes it was not fitted to.
<!-- verified: scenario run 1 (fresh agent, use_heaviside=True, Cauchy, 301 points): mu 96.49, RMS 11.56 kPa, HO 83.48 kPa at 1.15; shear 48.2 vs 14.7 kPa at gamma 0.5 -->

## Growth

`examples/growth/simple_growth.py` splits `F = A G` and evaluates the model at the elastic part
`A = F G⁻¹`, with a growth law for `G` stepped by forward Euler. It shows the pattern on uniaxial
tension; there is no growth class in the package, so the law and its parameters are yours.
