---
name: zero-mech-simulation
description: Build and run 0D cardiac mechanics models with zero-mech. Covers hyperelastic material laws (neo-Hookean, Holzapfel–Ogden), compressibility and active stress (the invariant and stretch conventions of fenicsx-pulse) as symbolic sympy expressions; stress–strain curves in uniaxial tension, equibiaxial stretch and simple shear; a spherical ventricle (one-fibre model) and the TriSeg model of two interacting ventricles as pressure–volume relations; exact thick-walled sphere and cylinder solutions to verify a finite element solver; growth; and 0D electromechanics with a prescribed active tension or the examples' ToR-ORd–Land cell model composed with gotranx, and how to couple a ventricle to a contraction model or a circulation model from another package. Use when the user wants stress–strain curves of a cardiac material law, a 0D ventricle or PV loop driven by a material model, ventricular interaction through the septum, a reference solution for a 3D mechanics solver, or a cheap electromechanics model.
---

# 0D cardiac mechanics with zero-mech

zero-mech writes cardiac mechanics as **symbolic expressions**: a `Model` (material, compressibility,
active stress) turns a deformation gradient into a strain energy and stresses with sympy, and
reduced geometries turn the wall stress into a **cavity pressure as a function of volume and active
tension**. That pressure is what a 0D circulation needs, and the fibre stretch it implies is what a
contraction model needs. Units are those of the parameters (kPa for the defaults; volumes in any
unit, mL in the examples). Docs: https://computationalphysiology.github.io/zero-mech, source
https://github.com/ComputationalPhysiology/zero-mech.

```python
import zero_mech

model = zero_mech.Model(material=zero_mech.material.HolzapfelOgden())  # incompressible, passive
lv = zero_mech.SphericalVentricle(
    model, V0=50.0, Vw=150.0, parameters={"a": 0.3, "b": 5.0, "a_f": 1.0, "b_f": 4.0, "a_s": 0.0, "a_fs": 0.0}
)  # mL; parameters in kPa
print(lv.pressure(120.0) * 7.50062, lv.pressure(120.0, Ta=60.0) * 7.50062)  # 12.3 and 144.7 mmHg
```
<!-- verified: the block above prints 12.288 and 144.652 -->

Your job: find out what the user wants to model, agree on the material, the geometry, the source
of active tension and what the ventricle pumps against, build it as a script, and check it before
handing it over. Work through the five steps below in order. Ask **one question at a time** (use
your agent's question tool if it has one, otherwise ask in plain text).

Reference files (read when a step needs them):

- [install.md](install.md) — installing zero-mech and the optional pieces
- [materials.md](materials.md) — the model's parts and parameters, active-stress conventions,
  experiments, stresses, getting numbers fast, growth
- [ventricles.md](ventricles.md) — `SphericalVentricle`, `TriSeg`, and the exact `ThickSphere` and
  `ThickCylinder`
- [electromechanics.md](electromechanics.md) — active tension: prescribed, from a contraction
  model, or from the examples' composed cell model; which stress measure it is
- [circulation.md](circulation.md) — the examples' own circuits, with measured loops, and what to
  watch when coupling to a circulation model
- [gotchas.md](gotchas.md) — things that go wrong silently, and what to do instead

## Step 1: Check the environment

```bash
python -c "import importlib.metadata as m, zero_mech as z; print(m.version('zero_mech'), z.__file__, hasattr(z, 'ThickSphere'))"
```

- **Version.** This skill describes zero-mech 0.3 (`ThickSphere`, `ThickCylinder` and
  `StretchActiveStress` are new in 0.3; the last value prints `False` on 0.2). If the import
  fails, see [install.md](install.md).
- Later, check only what the plan needs: numpy (arrays, the thick walls; a dependency only after
  0.3.0), scipy (root finding, time integration), matplotlib (figures), gotranx, odezoo and numba
  (the examples' cell model). A contraction or circulation model from another package: see
  Related skills.
- **Never install anything without asking.** Show the command and let the user run or approve it.

## Step 2: Interview the user

Ask one question at a time, multiple choice with an "other" option, and say why it matters when
that is not obvious. Skip a topic the user already answered (confirm instead), and one whose answer
would not change what you propose. Topics, in order:

1. **Goal** — stress–strain curves of a material law (to compare laws or fit data); a passive
   pressure–volume relation; a beating ventricle and its PV loop; two ventricles interacting
   (pulmonary hypertension, septal motion); electromechanics (calcium to pressure, Frank–Starling);
   an exact reference to verify a 3D finite element solver; growth.
2. **Material and parameters** — neo-Hookean or Holzapfel–Ogden, which parameter set and from
   where, in which unit; fibre and sheet directions; incompressible or not; whether fibres and
   sheets resist compression (`use_heaviside`). Data to fit, if any, and in which stress measure.
3. **Geometry** (for a ventricle) — one ventricle or both; its size (unloaded cavity and wall
   volume, or radius and thickness); for a 3D comparison, the mesh's geometry.
4. **Active tension** — none, a prescribed curve, a contraction model driven by calcium (which
   model, which calcium, and the sarcomere length of the unloaded wall, `SL_ref`, which moves the
   loop as much as a material parameter), or a whole cell model; the stress measure it is in.
5. **What the ventricle pumps against** — nothing (isovolumic or free contraction), a simple
   circuit, a calibrated closed loop; the heart rate; targets (pressures, volumes, stroke volume).
6. **Output** — expressions, numbers and figures, or code for another solver.

## Step 3: Propose alternatives

Present **2–3 approaches with trade-offs and a recommendation**. Typical axes:

- **Material** ([materials.md](materials.md)): neo-Hookean (one parameter, isotropic, the default;
  for checks and the exact sphere) vs Holzapfel–Ogden (fibres and sheets, eight parameters). Its
  default parameters are fitted to excised tissue and far too stiff for a ventricle (936 mmHg at
  120 mL where the examples' set gives 12): propose a set and say it is illustrative unless fitted.
- **Geometry** ([ventricles.md](ventricles.md)): `SphericalVentricle` (one stretch, microseconds a
  pressure, 2–12 % too stiff against the exact thick sphere) vs `TriSeg` (both ventricles and the
  septum; a small Newton solve per evaluation; needs `Ka` when active) vs `ThickSphere` /
  `ThickCylinder` (exact, passive sphere or fibre-aligned tube; for verification).
- **Active tension** ([electromechanics.md](electromechanics.md)): prescribed in time with a length
  dependence (no extra package; not physiological in shape) vs a contraction model driven by
  calcium from another package (tension and its stiffness from the stretch) vs the examples'
  ToR-ORd–Land model composed with gotranx (membrane potential to tension in one model; 30–62 s
  per run).
- **Circulation** ([circulation.md](circulation.md)): the examples' own few-line circuits
  (illustrative parameters; no extra package) vs a calibrated closed-loop circulation model from
  another package (atria, blood volume conserved; for physiological numbers).
- **Evaluation**: sympy expressions (exact, to inspect or print) vs `lambdify` (microseconds, for
  loops; numba on top for tight loops).

Then **summarise the plan** in a few lines (material and parameters with units and source, geometry,
tension and its stress measure, circuit, heart rate, `dt` and number of beats, what is recorded,
run time) and get an explicit yes before writing code.

## Step 4: Build it

Write a script (not a notebook unless asked) that the user can rerun:

- State **units at every boundary**: kPa from zero-mech, mmHg in the circuits (× 7.50062), ms and
  mM in the ToR-ORd model, and whatever the contraction model takes (often µM).
- Give parameters **by name** to the ventricles (`parameters={"a_f": 1.0}`; an unknown name raises
  `KeyError`), and substitute **symbols**, not strings, into expressions (`experiment["λ"]`,
  `model["p"]`, `material.default_parameters()`).
- Give a ventricle a **passive** model and its tension as `Ta`, converted to a Cauchy stress.
- Always pass `V0` and `Vw` to `SphericalVentricle`, by keyword.
- `lambdify` any expression evaluated in a loop.
- Advance a contraction model once per time step in your own time loop
  ([electromechanics.md](electromechanics.md)); for TriSeg pass its stiffness as `Ka`.
- Start from the matching example (`examples/ventricle/spherical_ventricle.py`,
  `examples/ventricle/triseg.py` (also pulmonary hypertension and hemorrhage),
  `examples/ventricle/frank_starling.py`,
  `examples/ventricle/thick_wall.py`, `examples/uniaxial_tension.py`, `examples/shear.py`) or from
  the blocks in the reference files.

## Step 5: Check, then hand over

1. **Units and parameters.** Every parameter has a unit and a source; the passive pressure at the
   end-diastolic volume is plausible (about 5–15 mmHg); with a contraction model the
   end-diastolic pressure is a few mmHg higher, from its diastolic tension.
   For material curves instead: check that the boundaries meant to be traction-free are (uniaxial tension
   with an anisotropic or compressible model needs free lateral stretches,
   [materials.md](materials.md)); one value reproduces a number in the reference files; a fit
   reports its residual and is checked in a loading mode it was not fitted to.
2. **It is periodic** (a beating ventricle). Compare the end-diastolic volume of the last two
   beats, for every case; report a beat whose EDV changed by less than about 0.1 mL. A changed
   load can need many more beats than the baseline.
3. **The numbers are physiological.** Against the user's targets, or a healthy adult (EDV about
   120–140 mL, SV about 70 mL, EF 0.5–0.65, LV peak about 120 mmHg, aorta about 120/80). With
   TriSeg the two stroke volumes agree; in a closed loop the blood volume stays constant. The fibre
   stretch stays in a muscle's range (the examples' loops span about 0.95 to 1.25 from slack). A
   preload response (Frank–Starling) depends on the passive parameters as much as on the tension
   model: compare it with a reference, and say so.
4. **The time step.** Run once more at `dt/2` and compare SV, peak pressures, the valve flows and
   the tension step by step. SV alone can hide a coupling that oscillates from step to step
   ([circulation.md](circulation.md)).
5. **The approximation.** For a spherical ventricle, say that the one-fibre model is a few percent
   too stiff for a realistic wall ([ventricles.md](ventricles.md)); for a verification, show the
   quadrature converged.

Hand over: the script, how to run it, the curves or loop and metrics against the targets, what was
checked, which parameters are illustrative, and the conventions you chose (tension stress measure,
`SL_ref`).

## Related skills

- **crossbridge-models** — active tension and its stiffness from calcium (Land 2017 and others), to
  drive a zero-mech ventricle; otherwise see https://computationalphysiology.github.io/crossbridge.
- **circulation-simulation** — calibrated closed-loop circulation models a zero-mech ventricle can
  pump into; otherwise see https://computationalphysiology.github.io/circulation.
- **gotranx-odes** — composing, splitting and generating code for cell models; otherwise see
  https://finsberg.github.io/gotranx.
- **pulse-simulation** — 3D cardiac mechanics with fenicsx-pulse, which shares zero-mech's material
  laws and active-stress conventions; otherwise see https://finsberg.github.io/fenicsx-pulse.

Use a related skill if it is available; if not, follow the link.

## Throughout

- **Never install without asking.**
- **State the units at every boundary**, and **say which parameters are illustrative**.
- Top pitfalls (all in [gotchas.md](gotchas.md)): default Holzapfel–Ogden parameters far too stiff;
  `V0` and `Vw` left out (1 on 0.3.0); the tension's stress measure; kPa vs mmHg; substituting by string
  name; a tension without length dependence or without `Ka` in TriSeg collapsing the loop.
