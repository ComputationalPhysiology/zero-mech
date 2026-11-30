# What the ventricle pumps against

A ventricle's pressure follows from its volume and its active tension, so it needs no equation of
its own: a circuit turns pressures into flows, and the flows give `dV/dt`.

## The examples' own circuits

| Example | Circuit | Integration |
|---|---|---|
| `examples/ventricle/spherical_ventricle.py` | a filling reservoir and a Windkessel artery for one ventricle, valves as one-way resistances | `solve_ivp(..., method="LSODA", max_step=1e-3)` |
| `examples/ventricle/triseg.py` | six compliances for two ventricles, systemic and pulmonary | `solve_ivp(..., method="LSODA", max_step=2e-3, rtol=1e-6)`, carrying TriSeg's `guess` from call to call in a closure |
| `examples/ventricle/frank_starling.py` | a reservoir and a two-element artery | forward Euler at 0.05 ms, the cell model stepped in the same loop |

Their parameters (`p_ven`, `R_per`, `C_art`, ... for one ventricle; `C_SA`, `R_sys`,
`stressed_volume`, ... for two) are in mmHg, mL and s, and are illustrative, not calibrated. They
are the place to start for a loop, or to change the circuit itself. With the examples' Holzapfel–Ogden
wall (`{"a": 0.3, "b": 5.0, "a_f": 1.0, "b_f": 4.0, "a_s": 0.0, "a_fs": 0.0}`, kPa) and their
prescribed tensions, the last beat (of 12 for the sphere, 30 for TriSeg) gives:

| Ventricle(s) | Result |
|---|---|
| sphere, `V0` 50, `Vw` 150 mL (`spherical_ventricle.py`) | EDV 108, ESV 36, SV 72 mL, LV peak 113 mmHg |
| TriSeg defaults, prescribed tension with `Ka` (`triseg.py`) | SV 62 mL; LV 122, RV 33 mmHg peak |
| same, pulmonary resistance `R_pul` × 4 | SV 42 mL; LV EDV 68 mL, peak 86 mmHg; RV EDV 150 mL, peak 43 mmHg |
| same, 500 mL less `stressed_volume` (hemorrhage) | SV 53 mL; LV 104, RV 23 mmHg peak |

**Pulmonary hypertension and hemorrhage** are already in `examples/ventricle/triseg.py`, as
changes to one circuit parameter (`R_pul`, `stressed_volume`), and plot the septal curvature
`state.Cm[1]` over the beat (sign convention in [ventricles.md](ventricles.md)). Start there for a load on
one ventricle. A changed load settles more slowly than the baseline (below).
<!-- verified: the examples' printed output in the docs build after this change (spherical_ventricle.py: EDV 108, ESV 36, SV 72, peak 113; triseg.py: Normal SV 62, LV 122, RV 33 mmHg; Pulmonary hypertension LV 68/26 mL 86 mmHg, RV 150/107 mL 43 mmHg, SV 42; Hemorrhage SV 53, LV 104, RV 23); triseg.py's R_pul = 4 * 0.146 and stressed_volume - 500 -->

## A calibrated closed loop

For physiological filling and afterload, atria, the pulmonary circulation and a conserved blood
volume, plug the ventricle into a 0D circulation model, such as circulation's `Regazzoni2020`
(see the circulation-simulation skill). On the zero-mech side:

- **Units.** zero-mech gives kPa; circulation models usually work in mmHg, mL and s: multiply by
  7.50062 inside the pressure function.
- **TriSeg** returns both pressures from one solve (`state.p_LV`, `state.p_RV`); carry
  `state.guess` from call to call.
- **A contraction model** in the pressure function must be advanced once per time step; whether
  that works depends on how the circulation model calls the function. Prefer your own time loop
  ([electromechanics.md](electromechanics.md)).
- **The time step.** An explicit coupling of a tension that falls with the shortening velocity
  can make the valve flows oscillate step by step while the stroke volume stays the same. In the
  `dt/2` check compare the valve flows and the tension over a beat, not only SV and peak
  pressures, and count the sign changes of the flow's increments: a handful per beat, not dozens.
- **Settling.** A changed load (a raised resistance, a new blood volume) can take many more beats
  to settle than the baseline: compare the end-diastolic volumes of the last two beats of every
  case, not only of the first.
