# Active tension and electromechanics

A ventricle contracts through its active tension `Ta`, the argument of `SphericalVentricle.pressure`
and `TriSeg.solve`, a **Cauchy stress along the fibres in the unit of the material parameters**
(kPa). It can come from three places: a prescribed function, a contraction model driven by
calcium (a separate package; see "From a contraction model" below), or the examples' cell model,
composed from published `.ode` and CellML files with gotranx.

## Which stress a tension is

Contraction models report a tension in one of two conventions ([materials.md](materials.md)):

- **force per reference area** (nominal): fenicsx-pulse's `formulation="stretch"`, zero-mech's
  `StretchActiveStress`. Cauchy stress = `λ Ta`.
- **second Piola–Kirchhoff**: fenicsx-pulse's default `formulation="invariant"`, zero-mech's
  `ActiveStress`. Cauchy stress = `λ² Ta`.

Pass the Cauchy value to the ventricle, and ask the user (or the tension model's documentation)
which convention the tension was calibrated in. The package's examples differ:
`examples/ventricle/frank_starling.py` passes the Land tension unchanged (as if it were already a
Cauchy stress), and the fibre examples put it into `ActiveStress`. Say which you chose. The choice
matters most where the afterload does not limit the tension, such as a free fibre
([materials.md](materials.md)).

## A prescribed tension

`examples/ventricle/spherical_ventricle.py` and `examples/ventricle/triseg.py` use an activation
in time times a linear dependence on the fibre stretch. **Keep the length dependence**: the active
part of the pressure, `Ta / (1 + 3 V / Vw)`, grows as the cavity shrinks, so a tension that does
not fall with shortening empties the ventricle. With the example's tension held at its value at
the end-diastolic stretch (60 kPa), the same ventricle and circuit eject to 2 mL (EF 0.99, peak
302 mmHg) instead of 36 mL (EF 0.66, 113 mmHg). In TriSeg the dependence goes into the solve as `Ka`
([ventricles.md](ventricles.md)).
<!-- verified: spherical_ventricle.py run as is: EDV 108, ESV 36, SV 72 mL, EF 66 %, peak 113 mmHg; with `return Ta_max * activation` (no length factor): ESV 2 mL, EF 99 %, peak 302 mmHg, stretch down to 0.80 -->

## From a contraction model

A contraction model (crossbridge's Land2017 and others; see the crossbridge-models skill) takes
the calcium, the sarcomere length and its rate, and returns the tension and its stiffness. On the
zero-mech side:

- The sarcomere length is `λ SL_ref`, with `λ = ventricle.stretch(V)` and its rate
  `ventricle.dstretch_dV(V) * dV/dt`. **`SL_ref`, the sarcomere length of the unloaded wall, is a
  parameter**: it moves the loop as much as a material parameter. Choose it with the user and say
  so.
- Convert the tension to a Cauchy stress (above) before passing it as `Ta`.
- For TriSeg also pass the stiffness of the Cauchy tension with respect to the stretch as `Ka`,
  about the stretch at which the tension holds (`stretch_ref`), per wall
  ([ventricles.md](ventricles.md)).
- A contraction model has state: advance it **once per time step**, in order, in your own time
  loop, as `examples/ventricle/frank_starling.py` does. Evaluated inside another solver's
  right-hand side (an adaptive `solve_ivp`, or a circulation model's pressure function) it would
  be advanced at trial points; check how that solver calls the function before relying on it
  ([circulation.md](circulation.md)).
- Calcium units differ: most cell models give mM; many contraction models take µM.

## From a cell model: the examples' composed ToR-ORd–Land model

The electromechanics examples use the ToR-ORd model of the human ventricular action potential
coupled to the Land model of contraction. `examples/electro-mechanics/compose_torord_land.py`
builds it with `gotranx.compose` from the two published models, which odezoo fetches (ToR-ORd as
CellML, Land 2017 as an `.ode` file), and the glue file
`examples/electro-mechanics/torord_land.glue.ode`. The glue passes the calcium `cai` to Land, adds
Land's troponin flux `J_TRPN` to the calcium balance, sets Land's intact-cell parameters, and adds
the two parameters through which the mechanics enters: `lmbda` (fibre stretch) and `dLambda` (its
rate, per ms).

- The model has 52 states, 137 parameters; time in ms, calcium in mM, `Ta` in kPa. Land's own
  parameters keep Land's units (`Tref` 120000 Pa). Its crossbridge states are `S`, `W`, `Zs`, `Zw`,
  `B`, `CaTRPN` and `Cd`.
- `compose_torord_land.load()` returns the coupled model; `load("zeta")` and `load("cai")` split
  it with `ODE.split` into a component `mechanics` and the rest (EP), for stepping the two at
  different time steps (`SPLITS` in the file):

  | Split | `mechanics` holds | It needs from EP | EP needs from it |
  |---|---|---|---|
  | `"zeta"` | `Zs`, `Zw` and `Ta` | `S`, `W` | `Zs`, `Zw` |
  | `"cai"` | all of Land (`B`, `CaTRPN`, `S`, `W`, `Zs`, `Zw`), `Ta` and `J_TRPN` | `cai` | `J_TRPN` |

  For another split call `ode.split("mechanics", inputs=[...], outputs=[...])` yourself.
- `compose_torord_land.generate(ode, name, scheme=..., ...)` writes Python code to
  `generated/<name>.py` (ignored by git) and imports it. The examples compose and generate on every
  run (a few seconds), so the code never goes stale after a change to the glue file.
- It needs gotranx 2.11 or later and odezoo (both in the `examples` extra), and network access the
  first time (odezoo caches the files). gotranx logs "Dropping a guard whose replacement failed its
  numeric check" while composing; it does not stop the run.
<!-- verified: compose_torord_land.load(): num_states 52, num_parameters 137, Tref 120000.0, no missing variables; load("zeta"/"cai") splits as tabled (tests/test_composed_cell_model.py); all seven examples below run after the change; the guard warnings printed by gotranx 2.11.0 -->

| Example | Mechanics | Coupling | Run time |
|---|---|---|---|
| `examples/ventricle/frank_starling.py` | spherical LV and a two-element circuit, 12 beats at 0.05 ms, numba | `lmbda` and `dLambda` from the ventricle each step | 36 s |
| `examples/electro-mechanics/electro_mechanics.py` | a fibre in uniaxial tension, free to shorten (`P11 = P22 = 0` by `scipy.optimize.root`) | from no feedback to full | 62 s |
| `examples/electro-mechanics/optimized.py` | the same fibre, stress and cell compiled with numba | full | 32 s |
| `examples/electro-mechanics/nh_torord_land_zeta_split.py` | the same fibre | the `"zeta"` split, mechanics and EP stepped apart | 30 s |

`nh_torord_land_monolithic.py`, `nh_torord_land_no_split.py` and `nh_torord_land_no_feedback.py`
are variants of the fibre coupling that are not in the docs.

- `examples/ventricle/frank_starling.py` computes `Ta` from the four crossbridge states each step
  instead of calling `monitor_values` (all monitored values), and checks it against the model
  once. Land's `Tref` is in Pa there: divide by 1000 for kPa.
- The fibre examples apply the tension through `ActiveStress` (the `invariant` convention).
- Its Frank–Starling curve (filling pressure 2 to 16 mmHg): EDV 70 to 125 mL, SV 43 to 73 mL.
<!-- verified: frank_starling.py output with the composed model: filling 2.0 mmHg EDV 69.9 SV 42.9 ... 16.0 mmHg EDV 125.2 SV 73.2; run times from the docs build (jupyter-book build, sequential) -->
