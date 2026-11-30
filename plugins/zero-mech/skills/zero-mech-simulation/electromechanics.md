# Active tension and electromechanics

A ventricle contracts through its active tension `Ta`, the argument of `SphericalVentricle.pressure`
and `TriSeg.solve`, a **Cauchy stress along the fibres in the unit of the material parameters**
(kPa). It can come from three places: a prescribed function, a contraction model driven by
calcium (crossbridge), or a cell model's `.ode` file through gotranx (the package's
electromechanics examples).

## Which stress a tension is

Contraction models report a tension in one of two conventions ([materials.md](materials.md)):

- **force per reference area** (nominal): crossbridge's models (its docs write the active stress
  as `Ta F f0 ⊗ f0 / |F f0|`), fenicsx-pulse's `formulation="stretch"`, zero-mech's
  `StretchActiveStress`. Cauchy stress = `λ Ta`.
- **second Piola–Kirchhoff**: fenicsx-pulse's default `formulation="invariant"`, zero-mech's
  `ActiveStress`. Cauchy stress = `λ² Ta`.

Pass the Cauchy value to the ventricle and say which convention you assumed. The package's
examples pass the Land tension unchanged (as if it were already a Cauchy stress); the fibre
examples put it into `ActiveStress`. For a spherical LV in a closed loop the difference was
small: SV 68.9, 68.9 and 68.7 mL and ESV 51.6, 50.6 and 49.9 mL for unchanged, `λ Ta` and
`λ² Ta` (the loop below). It matters more where the tension is not limited by the afterload, such
as a free fibre ([materials.md](materials.md)).
<!-- verified: land_lv.py as-is / nominal / pk2, 20 beats at dt 0.5 ms: SV 68.9 / 68.9 / 68.7, ESV 51.6 / 50.6 / 49.9 mL; crossbridge docs/models/index.md ("Active stiffness and stable coupling") for its P_act; examples/ventricle/frank_starling.py passes active_tension(...) to ventricle.pressure as is; the nh_torord_land_*.py examples use ActiveStress -->

## A prescribed tension

`examples/ventricle/spherical_ventricle.py` and `examples/ventricle/triseg.py` use an activation
in time times a linear dependence on the fibre stretch. **Keep the length dependence**: the active
part of the pressure, `Ta / (1 + 3 V / Vw)`, grows as the cavity shrinks, so a tension that does
not fall with shortening empties the ventricle. With the example's tension made independent of the
stretch, the closed-loop run below went to NaN within a beat. In TriSeg the dependence goes into
the solve as `Ka` ([ventricles.md](ventricles.md)).
<!-- verified: circ_lv_nolen.py (the prescribed tension of spherical_ventricle.py without its length factor) in Regazzoni2020(p_LV=...): NaN; with the factor: SV 75.6 mL, EF 0.57, LV 136/2.9 mmHg, aorta 134/85, the same at dt 0.5 ms -->

## From calcium: crossbridge

crossbridge's models take calcium (µM), the sarcomere length (µm) and its rate, and return the
tension (kPa) and the active stiffness `Ka`. For intact human muscle use Land2017 with
`Land2017.torord_land_parameters()` (or `whole_organ_parameters()`); its defaults are skinned-cell
values that give a few tenths of a kPa (see the crossbridge-models skill). The sarcomere length is
`λ SL_ref`, and **`SL_ref` is a parameter**: choose it and say so.

A ventricle for circulation's `Regazzoni2020(p_LV=...)` (mmHg from mL and s), with the cell
advanced once per time step:

```python
import logging
from pathlib import Path

import numpy as np
import zero_mech
from crossbridge import Land2017, calcium_trace
from circulation.regazzoni2020 import Regazzoni2020

kPa_to_mmHg = 7.50062
soft = {"a": 0.3, "b": 5.0, "a_f": 1.0, "b_f": 4.0, "a_s": 0.0, "a_fs": 0.0}  # kPa, illustrative
lv = zero_mech.SphericalVentricle(
    zero_mech.Model(material=zero_mech.material.HolzapfelOgden()), V0=50.0, Vw=150.0, parameters=soft
)


class LandVentricle:
    """p_LV(V, t) in mmHg: a zero-mech ventricle whose tension comes from Land2017."""

    def __init__(self, ventricle, SL_ref=1.8, beat=0.8):
        self.ventricle, self.SL_ref, self.beat = ventricle, SL_ref, beat
        self.cell = Land2017(num_cells=1, params=Land2017.torord_land_parameters())
        for _ in range(1000):  # 1 s at diastolic calcium: past the start-up transient
            self.cell.advance_step(1e-3, 0.08, SL_ref)
        self.t_prev, self.lam_prev, self.Ta = None, None, 0.0

    def calcium(self, t):  # µM; replace with your cell model's transient
        return float(calcium_trace(t, c0=0.08, cmax=0.5))

    def __call__(self, V, t):
        lam = float(self.ventricle.stretch(V))
        if self.t_prev is not None and t != self.t_prev:  # a new time step: advance to t
            dt = (t - self.t_prev) % self.beat  # with num_beats, t restarts at 0 each beat
            dSL = (lam - self.lam_prev) * self.SL_ref / dt
            self.cell.advance_step(dt, self.calcium(self.t_prev), lam * self.SL_ref, dSL)
            self.Ta = float(self.cell.get_active_tension()[0])  # kPa, per reference area
        self.t_prev, self.lam_prev = t, lam
        return float(self.ventricle.pressure(V, lam * self.Ta)) * kPa_to_mmHg  # Cauchy: λ Ta


logging.disable(logging.INFO)  # circulation logs two tables per model
model = Regazzoni2020(p_LV=LandVentricle(lv), outdir=Path("results-land-lv"))
dt = 5e-4  # s; at 1 ms the valve flows chatter (below)
history = model.solve(num_beats=20, dt=dt)
n = round(0.8 / dt)  # steps in the last beat
V, p = np.asarray(history["V_LV"][-n:]), np.asarray(history["p_LV"][-n:])
print(f"SV {V.max() - V.min():.1f} mL, EF {(V.max() - V.min()) / V.max():.2f}, p {p.max():.0f}/{p.min():.0f} mmHg")
```

This gives SV 68.9 mL, EF 0.58, LV 122/10 mmHg and aorta 121/79 mmHg, periodic to 0.002 mL per
beat, in 8 s. `SL_ref` 1.7, 1.8 and 2.0 µm give SV 58.8, 68.9 and 78.9 mL (EF 0.45, 0.58, 0.76):
it moves the loop as much as any material parameter.

**Use `dt` 0.5 ms here, and check the flows, not only SV.** At 1 ms the explicit coupling
oscillates during ejection: the aortic valve flow `Q_AV` flips direction 77 times in the beat
(45 at 2 ms), peaking at 1602 mL/s (2452) against 764 mL/s at 0.5 and 0.25 ms, and the LV peak
is 123.2 mmHg (127.0) against 122.0. SV hides it (68.90 against 68.92 mL). The tension falls with
the shortening velocity, and an explicit valve step overshoots it; linearising the tension with
`Ka` (as for TriSeg) did not help, because the cell is already advanced at the current stretch.
The prescribed tension and both TriSeg loops in [circulation.md](circulation.md) showed no such
flips at 1 ms. Count the sign changes of `numpy.diff(history["Q_AV"])` over the last beat; there
should be a handful, not dozens.

**Diastolic tension.** Land2017 keeps about 2 kPa of tension at the diastolic calcium (0.08 µM),
which adds about 4 mmHg to the filling pressure: the passive pressure at the EDV is 12.1 mmHg,
the end-diastolic pressure about 17. Compare both with a target, and say which you report.

- It relies on circulation's forward Euler calling `p_LV` once per step at that step's time (plus
  once at the start). A scipy `method=` evaluates trial points out of order and would advance
  the cell wrongly; keep forward Euler, or write your own time loop.
- The calcium here is synthetic and the same every beat. From a cell model, step it in the same
  loop and pass its calcium in µM (most cell models, ToR-ORd included, use mM and ms).
- The spherical ventricle ran stably without `Ka`. TriSeg needs it: per wall, the Cauchy tension
  `λ Ta` and its derivative `Ta + λ Ka SL_ref / SL0` (`Ka` from `get_active_stiffness()` is per
  unit `SL / SL0`, with `SL0` from `Land2017.default_parameters()`), about the last step's
  stretch (`stretch_ref`). The class is in [circulation.md](circulation.md).
<!-- verified: the block above run as written: SV 68.9, EF 0.58, p 122/10; land_lv.py nominal at dt 5e-4: EDV change 0.002 mL/beat, 8 s; SL_ref 1.7 / 1.8 / 2.0 at 5e-4: SV 58.8 / 68.9 / 78.9, EF 0.45 / 0.58 / 0.76; chatter.py (flips = sign changes of diff(Q_AV) with |step| > 50 mL/s over the last beat): Land sphere at dt 2e-3 / 1e-3 / 5e-4 / 2.5e-4: 45 / 77 / 0 / 0 flips, Q_AV max 2452 / 1602 / 764 / 764, p_LV max 126.95 / 123.17 / 121.95 / 121.99, SV 69.28 / 68.90 / 68.92 / 68.94; prescribed sphere 1 flip at 1 ms; TriSeg spring and Land 0 flips at 1 ms; land_ka.py (Ka-linearised tension): 45 / 77 / 0 flips at 2 / 1 / 0.5 ms; fs.py: Land2017 Ta at the end of the beat 1.94 kPa, passive pressure at EDV 12.1 mmHg; the end-diastolic pressure 17.0 at mitral closure from scenario run 2; the chatter found by scenario run 2; the call pattern (1601 calls for 2 beats at 1 ms: t = 0 twice, then one per step, wrapping to 0 each beat) instrumented in a scratch script -->

## From a cell model's `.ode` file: gotranx

The examples couple ToR-ORd and Land in one file, `examples/electro-mechanics/ToRORd_dynCl_endo.ode`
(52 states, 140 parameters; time in ms, calcium in mM, `Ta` in kPa with `Tref` 120 kPa). The
mechanics enters through two parameters, `lmbda` (fibre stretch) and `dLambda` (its rate, per ms),
and the tension leaves as the monitored value `Ta`. Generate the code with gotranx and set the
two parameters each step:

| Example | Mechanics | Coupling | Run time |
|---|---|---|---|
| `examples/ventricle/frank_starling.py` | spherical LV and a two-element circuit, 12 beats at 0.05 ms, numba | `lmbda` and `dLambda` from the ventricle each step | 36 s |
| `examples/electro-mechanics/electro_mechanics.py` | a fibre in uniaxial tension, free to shorten (`P11 = P22 = 0` by `scipy.optimize.root`) | from no feedback to full | 44 s |
| `examples/electro-mechanics/optimized.py` | the same fibre, stress and cell compiled with numba | full | 30 s |
| `examples/electro-mechanics/nh_torord_land_zeta_split.py` | the same fibre | the Land model's distortion states (`Zetas`, `Zetaw`, and `Cd`) stepped apart from the rest of the cell (`ToRORd_dynCl_endo_zetasplit.ode`, component `mechanics`) | 23 s |

`nh_torord_land_monolithic.py`, `nh_torord_land_no_split.py` and `nh_torord_land_no_feedback.py`
are variants of the fibre coupling that are not in the docs; `ToRORd_dynCl_endo_caisplit.ode` and
`ToRORd_dynCl_endo_catrpnsplit.ode` split the file at the calcium (`cai`) or at the troponin
(`CaTrpn`) instead: their `mechanics` component is missing that variable.
<!-- verified: gotranx.load_ode of the four files: the mechanics component's states (zetasplit: Cd, Zetas, Zetaw; caisplit: CaTrpn, Cd, TmB, XS, XW, Zetas, Zetaw; catrpnsplit: the same without CaTrpn) and missing variables (XS, XW; cai; CaTrpn). Run times from the docs build's execution cache (jupyter-book build on 0.3.0 + this branch's parent: frank_starling 35.6 s, electro_mechanics 44.3, optimized 29.5, zeta_split 23.1); "Num states 52", "Num parameters 140" printed by gotranx in frank_starling's output; Tref = 120 kPa and the lmbda/dLambda indices in frank_starling.py; dLambda scaled by 1e-3 to 1/ms there -->

- The examples write the generated module next to themselves (`ToRORd_dynCl_endo.py`, and
  `ToRORd_dynCl_endo_optimized.py` from `optimized.py`, which `.gitignore` does not cover) and
  regenerate it only if it is missing: delete it after changing the `.ode` file.
- `examples/ventricle/frank_starling.py` computes `Ta` from the four crossbridge states each step
  instead of calling `monitor_values` (all monitored values), and checks it against the file
  once. gotranx 2.10 logs "Dropping a guard whose replacement failed its numeric check" while
  generating this file; it does not stop the run.
- The fibre examples apply the tension through `ActiveStress` (the `invariant` convention).
- Its Frank–Starling curve (filling pressure 2 to 16 mmHg): EDV 68 to 125 mL, SV 46 to 77 mL.
<!-- verified: frank_starling's printed output in the docs build: filling 2.0 mmHg EDV 68.0 SV 45.7 ... 16.0 mmHg EDV 124.7 SV 76.9; the gotranx warning in its output; git status after the docs build shows examples/electro-mechanics/ToRORd_dynCl_endo_optimized.py untracked -->
