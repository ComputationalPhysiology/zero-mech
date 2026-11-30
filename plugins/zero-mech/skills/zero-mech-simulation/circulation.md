# What the ventricle pumps against

A ventricle's pressure follows from its volume and its active tension, so it needs no equation of
its own: a circuit turns pressures into flows, and the flows give `dV/dt`. Three choices:

| Circuit | What it is | When |
|---|---|---|
| The examples' own | a few lines of Python: a filling reservoir and a Windkessel artery for one ventricle (`examples/ventricle/spherical_ventricle.py`), six compliances for two (`examples/ventricle/triseg.py`), integrated with `scipy.integrate.solve_ivp` | to see the mechanics with the fewest parts; parameters illustrative |
| circulation's `Regazzoni2020` | closed loop, four chambers with atria and smooth valves, systemic and pulmonary circulation, defaults calibrated to a healthy adult; the ventricles replaced through `p_LV`, `p_RV` or `p_BiV` | physiological filling and afterload, blood volume conserved, both ventricles (see the circulation-simulation skill) |
| circulation's `ThreeElementWindkessel` | one ventricle filled from a fixed venous pressure against a three-element afterload; `p_LV_func` | an LV alone against a standard afterload |

With circulation the units are **mL, mmHg and s**: multiply a zero-mech pressure in kPa by
7.50062. Its forward Euler (the default `method`) at `dt` 1 ms calls the pressure function once per
step; with `solve(num_beats=...)` the time it passes restarts at 0 each beat, so write the
activation as a function of the time within the beat. Pass `outdir=Path(...)` (a `Path`, not a
string) to keep its output files out of the working directory.

## Measured loops

Each with the examples' Holzapfel–Ogden wall (`{"a": 0.3, "b": 5.0, "a_f": 1.0, "b_f": 4.0, "a_s":
0.0, "a_fs": 0.0}`), the last of 20–30 beats at 75 bpm:

| Ventricle(s) | Tension | Circuit | Result |
|---|---|---|---|
| sphere, `V0` 50, `Vw` 150 mL | the example's prescribed one | own (`spherical_ventricle.py`) | EDV 108, ESV 36, SV 72 mL, LV peak 113 mmHg |
| same | same | `Regazzoni2020(p_LV=...)` | SV 75.6 mL, EF 0.57, LV 136/2.9, aorta 134/85 mmHg |
| same | same | `ThreeElementWindkessel(p_LV_func=...)` | SV 64.7 mL, EDV 108 mL, LV 136/0.7 mmHg |
| same | Land2017, `SL_ref` 1.8 µm | `Regazzoni2020(p_LV=...)`, `dt` 0.5 ms | SV 68.9 mL, EF 0.58, LV 122/10, aorta 121/79 mmHg ([electromechanics.md](electromechanics.md)) |
| TriSeg defaults | prescribed spring (`Ka` from the activation) | own (`triseg.py`) | SV 62 mL; LV 122, RV 33 mmHg peak |
| same | same | `Regazzoni2020(p_BiV=...)` | SV 71.3 mL; LV 125/5.2, RV 31/1.0, aorta 123/79, pulmonary 24/21 mmHg |
| same | Land2017 per wall, with `Ka` | `Regazzoni2020(p_BiV=...)` (below) | SV 66.3 mL; LV 117/12.5, RV 26/2.9, aorta 116/76 mmHg |

The four Regazzoni2020 runs were periodic (EDV change under 0.01 mL per beat), conserved its
1618 mL, and gave the same SV to 0.1 mL at half the time step. The Land-driven sphere needs `dt`
0.5 ms: at 1 ms its valve flows chatter while SV stays the same
([electromechanics.md](electromechanics.md)); the others showed no chatter at 1 ms. Run times per
20 beats: 3–8 s for a sphere and 4–9 s for TriSeg at 1 ms.
<!-- verified: chatter.py: aortic-flow sign flips over the last beat at 1 ms: prescribed sphere 1, TriSeg spring 0, TriSeg Land 0, Land sphere 77 (0 at 0.5 ms); own circuits: the examples' printed output in the docs build; circ_lv.py (30 beats, dt 1e-3 and 5e-4: SV 75.6 both, EDV of the last three beats equal to 0.01 mL); the ThreeElementWindkessel run in a scratch script (20 beats, not checked for periodicity or dt); land_lv.py (20 beats, dEDV 0.002, dt 5e-4 SV 68.9); triseg_biv.py spring (dEDV 0.005, dt 5e-4 SV 71.3) and land (dEDV 0.007, dt 5e-4 SV 66.3); Total 1617.9 in all four; run times 3.6, 5, 4, 9 s -->

## Changing the blood volume: preload and the Frank–Starling response

Start from an initial state with more or less blood in the systemic veins, and run to a periodic
state. The defaults carry pint units; strip them first:

```python
from circulation import base  # LandVentricle, lv, Regazzoni2020, Path: as in electromechanics.md

C_VEN = base.remove_units(Regazzoni2020.default_parameters())["circulation"]["SYS"]["C_VEN"]
state = base.remove_units(Regazzoni2020.default_initial_conditions())
state["p_VEN_SYS"] += 300.0 / C_VEN  # +300 mL of stressed volume (mL / (mL/mmHg))
model = Regazzoni2020(p_LV=LandVentricle(lv), outdir=Path("results-plus-300"))
history = model.solve(num_beats=20, dt=5e-4, initial_state=state)  # Total 1918 mL
```

This changes the **stressed** volume, of which Regazzoni2020 holds 1618 mL (see the
circulation-simulation skill for what that means against a person's 5 L). For a withdrawal or
infusion at a given rate, use circulation's `"external"` flows instead; they need `solve(T=...)`,
and then the activation must use `t % beat` itself. With the Land-driven sphere above (`dt` 0.5
ms), -300, 0 and +300 mL give EDV 112.1, 119.5 and 127.0 mL and SV 64.3, 68.9 and 73.0 mL,
settled to 0.04 mL per beat in 20 beats. Regazzoni2020's own elastance ventricle gives EDV 118.5,
136.8 and 155.1 mL and SV 56.3, 69.8 and 83.3 mL: the illustrative wall is much stiffer in
diastole, so most of the added blood stays in the veins. The Frank–Starling slope is a property
of the passive parameters as much as of the tension model; say so when reporting it.
<!-- verified: fs.py (the block above with the LandVentricle class of electromechanics.md, dt 5e-4, for -300 / 0 / +300 mL, and the same with Regazzoni2020's own LV): Total 1317.9 / 1617.9 / 1917.9; Land EDV 112.1 / 119.5 / 127.0, SV 64.3 / 68.9 / 73.0, last-beat EDV change -0.031 / 0.002 / 0.040; elastance EDV 118.5 / 136.8 / 155.1, SV 56.3 / 69.8 / 83.3; default_initial_conditions() raises DimensionalityError on += without remove_units; the recipe from scenario run 2 -->

## Two ventricles in Regazzoni2020: TriSeg with Land2017 per wall

`p_BiV(V_LV, V_RV, t)` returns both pressures in mmHg. One Land2017 cell per wall, its tension
converted to a Cauchy stress (`λ Ta`), and its stiffness passed as `Ka` so that the walls stay
stable ([ventricles.md](ventricles.md)):

```python
import logging
from pathlib import Path

import numpy as np
import zero_mech
from crossbridge import Land2017, calcium_trace
from circulation.regazzoni2020 import Regazzoni2020

kPa_to_mmHg, SL_ref = 7.50062, 1.8  # µm
soft = {"a": 0.3, "b": 5.0, "a_f": 1.0, "b_f": 4.0, "a_s": 0.0, "a_fs": 0.0}  # kPa, illustrative
triseg = zero_mech.TriSeg(zero_mech.Model(material=zero_mech.material.HolzapfelOgden()), parameters=soft)
SL0 = Land2017.default_parameters()["SL0"]  # crossbridge's Ka is per unit SL / SL0


class LandBiV:
    """p_BiV(V_LV, V_RV, t) in mmHg: TriSeg with one Land2017 cell per wall (LW, SW, RW)."""

    def __init__(self, beat=0.8):
        self.beat = beat
        self.cell = Land2017(num_cells=3, params=Land2017.torord_land_parameters())
        for _ in range(1000):  # 1 s at diastolic calcium
            self.cell.advance_step(1e-3, 0.08, np.full(3, SL_ref))
        self.guess, self.t_prev = None, None
        self.lam, self.Ta, self.Ka = np.ones(3), np.zeros(3), np.zeros(3)

    def _solve(self, V_LV, V_RV):
        # Cauchy tension λ Ta and its derivative in λ, about the last step's stretch
        state = triseg.solve(
            V_LV, V_RV, Ta=self.lam * self.Ta, Ka=self.Ta + self.lam * self.Ka,
            stretch_ref=self.lam, guess=self.guess,
        )  # fmt: skip
        self.guess = state.guess
        return state

    def __call__(self, V_LV, V_RV, t):
        if self.t_prev is not None and t != self.t_prev:  # a new time step: advance to t
            dt = (t - self.t_prev) % self.beat
            lam = np.asarray(self._solve(V_LV, V_RV).stretch)
            ca = float(calcium_trace(self.t_prev, c0=0.08, cmax=0.5))  # µM
            self.cell.advance_step(dt, ca, lam * SL_ref, (lam - self.lam) * SL_ref / dt)
            self.Ta = self.cell.get_active_tension().copy()  # kPa, per reference area
            self.Ka = self.cell.get_active_stiffness() * SL_ref / SL0  # per unit stretch
            self.lam = lam
        self.t_prev = t
        state = self._solve(V_LV, V_RV)
        return state.p_LV * kPa_to_mmHg, state.p_RV * kPa_to_mmHg


logging.disable(logging.INFO)
model = Regazzoni2020(p_BiV=LandBiV(), outdir=Path("results-triseg"))
history = model.solve(num_beats=20, dt=1e-3)
for side in ("LV", "RV"):
    V, p = np.asarray(history[f"V_{side}"][-800:]), np.asarray(history[f"p_{side}"][-800:])
    print(f"{side}: SV {V.max() - V.min():.1f} mL, p {p.max():.0f}/{p.min():.1f} mmHg")
```

- The two stroke volumes must agree on the limit cycle (66.3 and 66.4 mL here); a difference
  that does not shrink over the beats means the run has not settled or the walls are unstable.
- The wall areas and volumes (`Am_ref`, `Vw`) set the ventricles' sizes as much as the material
  does; the defaults are one adult heart in Lumens et al.'s model, not a fit to a patient.
- The calcium is the same in every wall here; a wall-specific transient (a septal or free-wall
  infarct, dyssynchrony) goes in per wall.
<!-- verified: the block above is triseg_biv.py's land mode rearranged; triseg_biv.py land: LV SV 66.3, p 117/12.5, RV SV 66.4, p 26/2.9 -->

## The examples' own circuits

Their parameters (`p_ven`, `R_per`, `C_art`, ... for one ventricle; `C_SA`, `R_sys`,
`stressed_volume`, ... for two) are illustrative, not calibrated. They integrate with
`solve_ivp(..., method="LSODA", max_step=1e-3)` (one ventricle) or `max_step=2e-3, rtol=1e-6`
(TriSeg), carrying TriSeg's `guess` from call to call in a closure. They are the place to start
for a loop with no circulation package, or to change the circuit itself; for a calibrated
closed loop use Regazzoni2020.
