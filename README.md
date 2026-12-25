# w7x-twin

A first-principles physics workbench, real-time operational digital twin, and interactive
three-dimensional WebGL facility and in-vessel environment of the Wendelstein 7-X
stellarator. Starting from the twenty-two-circuit magnet geometry, CAD-cut plasma-facing
components and calibrated metrology, `w7x-twin` couples free-boundary 3D ideal and
stepped-pressure MHD equilibria, native 12-surface and 4D drift-kinetic neoclassical
transport, `stella`-calibrated two-temperature gyrokinetic turbulence, 3D multi-tube and
stochastic-finger `H₂/H₂⁺` MAR divertor exhaust, eleven 3D forward synthetic diagnostics,
parametric and 26-DOF Gaussian-Process Bayesian tomography, a sub-millimetre 22-circuit 3D
equilibrium surrogate, a C99-accelerated `1.46 kHz` 37-state radial transport-PDE Kalman
observer with two-rate CUDA VMEC++ supervisory anchoring, plant-interlocked Model
Predictive Strike-Line Control, CAD-constrained photogrammetry, and a playable first-person
walkthrough of the IPP Greifswald Experimental Torus Hall and twisted vacuum vessel.

All commands, synthetic diagnostics, real-time observers, binary CODAC loopback rings, the
self-contained 3D viewer (`artifact/w7x_twin3d.html`), and the 141-test suite run
completely offline by default from packaged machine files; live IPP `CoilsDBRest` and
`ArchiveDB` HTTP streams are strictly opt-in via environment variables.

- **[`USAGE.md`](USAGE.md)**: complete 48-command CLI reference, Windows/macOS/Linux
  installation matrix, playable first-person (`FPS`) controls and physics launchers,
  photogrammetry workflow, and Python API recipes.
- **[`docs/physics.md`](docs/physics.md)**: topic-by-topic equations, numerical
  discretisations, and benchmark tables against published W7-X measurements.
- **[`results/DIGEST.md`](results/DIGEST.md)**: SHA-256-stamped scalar and array digest of
  every record under `results/`.

![The coil set cut open, with traced magnetic field lines winding through the plasma volume](docs/w7x_twin_hero.jpg)

*The seventy superconducting coils, cut open to show the traced magnetic field winding
through the plasma volume.*

## Magnet system and physical asset

Twenty-two independently powered circuits, plasma-facing target and baffle contours,
cryogenic `316LN` coil-casing structural mechanics, and actively water-cooled `CuCrZr`/`CFC`
high-heat-flux (`HHF`) divertor thermo-hydraulics.

| Circuits | Coils | Turns | Geometry |
|---|---|---|---|
| `npc1`–`npc5` | 50 non-planar modular, five types | 108 | IPP winding-pack filament model |
| `pca`, `pcb` | 20 planar, two types | 36 | IPP winding-pack filament model |
| `trim_a1`–`trim_a4` | 4 trim coils, type A, 3.5 × 3.3 m | 48 | reconstructed; mounting radius from CAD |
| `trim_b1` | 1 trim coil, type B, 2.8 × 2.2 m | 72 | reconstructed; mounting radius from CAD |
| `cc1u`–`cc5l` | 10 in-vessel control coils, one circuit each | 8 | reconstructed from published dimensions |

The control coils are one circuit each: the machine drives them as toroidal harmonics,
and an `n = 2` pattern needs ten independent currents.

Plasma-facing components are carried alongside the vessel contour: the horizontal and
vertical divertor targets, the baffles and the scraper element, each as toroidal cuts of a
poloidal contour over part of a field period, completed by the five-fold rotation and the
stellarator symmetry that maps the upper units onto the lower ones.

The superconducting filaments are winding-pack centres, and `hardware/coils.py` expands
each into one filament per conductor turn (`6120` turns total). The non-planar pack is 108
turns as twelve layers of nine: 155.6 mm across the turns at a 17.5 mm pitch, and 215.9 mm
across the layers, the distance between the engineering model's brick face planes, an
18.2 mm layer pitch. The planar packs measure 105.0 mm across the turns and 108.9 mm across
the layers, and every pitch comes from that model. Under electromagnetic `I dl × B` loads
(`10.3 MN` net on a non-planar coil at `1.40 MA-turns`), `hardware/coils.py` solves 3D
12-DOF Timoshenko curved space-frame deflections (`0.98 mm` standard), incremental Coulomb
stick-slip inter-coil pad contact hysteresis (`114.1 µm` peak remanence), and 8-node
isoparametric `Hex8` B-bar continuum solid `316LN` casing and bolted central-ring flange
von Mises stresses at `4.2 K` (`57.0 MPa` body peak, `54.3 MPa` flange peak, `13.15×` yield
safety factor), while `hardware/walls.py` solves 10-unit HHF `CuCrZr`/`CFC` swirl-tube
subcooled nucleate boiling, cooling-water calorimetry, and Tong-75 CHF burnout margins
(`10.38×` at `4.1 MW/m²`, `4.18×` at the `10 MW/m²` design rating).

Trim and control coil windings are reconstructions from published dimensions. The
mounting radius is 7.570 m, the outer vessel's outboard surface through the mounting
band, consistent with the 7.000 to 7.690 m the measured 1/1 correction pins; a Sobol
scan puts nearly the whole error-field bound on this one parameter at a correlation of
−0.96. `hardware/coils.py` also reads live polylines from IPP's `CoilsDBRest` when
`W7X_TWIN_COILSDB_URL` is set, or consumes local CoilsDB JSON dumps and the calibrated
70-coil post-shim laser-tracker metrology set (`data/coils.w7x_asbuilt`) offline.

Two single-filament sets of the superconducting coils are in circulation, `coils.w7x` and
`coils.w7x_v001`. They carry the same non-planar coils and differ in the planar ones; the
second is the CAD set, published by simsopt's configuration zoo as an order-48 Fourier fit.
The provenance record compares the file this package runs on against that fit and finds
the same filaments on all seven coils, so this is the CAD set.

### CAD checks and photogrammetry

`w7x-twin cad` writes `results/hardware/cad_geometry.json` from the IPP CAD
models [15]: the pack sections above, the mounting radius, the filaments 9.6 mm median
from the coil solids' mid-surfaces, `vessel.part` 13.3 mm median from the vessel model,
the divertor target contours on the released surfaces to 0.0 mm median and the baffles
to 1.3 mm with the scraper element absent from the release, and the plasma model
20.4 mm median and 62.1 mm at the 95th percentile from the twin's boundary, the tail at
the high-curvature tips near the triangular plane. The raw IPP `CATPRT-088621`–`088633`
STEP solids remain under IPP distribution terms and are not redistributed in the
repository: `prepare` applies the packaged CAD-cut contour set (`records/pfc_recut.json`)
and `cad` carries forward the measured B-rep sections when `data/cad/*.stp` is absent,
re-measuring every solid whenever an IPP STEP release is placed under `data/cad/`.
`hardware/cad.py` also provides CAD-constrained multi-view photogrammetry: normalized DLT
plus `SE(3)` Gauss-Newton `PnP` pose registration onto 3D STEP fiducials, multi-view
epipolar triangulation for out-of-CAD port and hall landmarks, and `(n · v)²`
specular-filtered projective RGB radiance and Shape-from-Shading micro-relief baking.

### Geometry version

`hardware/machine.py` hashes the coil set, the constructed trim and control windings,
the field grid, the boundary template, the vessel contour and the plasma-facing
components, and reports one version over them:

```
geometry 8238f093297b [epoch=hhf coils=a1810c5f12e7 constructed=77ab55b77de4
                       grid=dbbc11b5c45b template=87594b3f5beb
                       vessel=864272f7575e components=105f4d7749eb]
```

W7-X has run three in-vessel configurations, and to a model that traces field lines onto
plasma-facing components they are different machines: an inertially cooled limiter through
OP1.1, an inertially cooled test divertor unit through OP1.2, and the actively cooled
divertor from OP2. `machine.EPOCHS` maps campaigns onto them, so a campaign identifier
resolves an epoch and a result names the machine it belongs to:

```
limiter  bdf10002c27d    0 components   OP1.1
tdu      efc09b9aefc1    9 components   OP1.2a, OP1.2b
hhf      8238f093297b   10 components   OP2.1 through OP2.5
```

Each consumer keys on the parts it reads. An equilibrium depends on the coil set and the
field grid, so its cache keys on that subset and is the same in all three epochs.

### Sources

| What | Where |
|---|---|
| `coils.w7x`, `axis_coefficients_w7x.csv` | [`proximafusion/vmecpp_large_cpp_tests`](https://github.com/proximafusion/vmecpp_large_cpp_tests) |
| Field grid, R ∈ [4.3, 6.7] m, Z ∈ [−1.2, 1.2] m, 121 × 121 × 36 per period | the coils file's own `&MGRID_NLI` namelist |
| Vessel contour, 41 toroidal cuts of 73 points per period | [`ORNL-Fusion/util-library`](https://github.com/ORNL-Fusion/util-library) |
| Divertor and baffle contours | cut from the released solids [15] by the `cut-contours` command; the scraper element, absent from the release, from `ORNL-Fusion/util-library` |
| CAD models and winding-pack model | Max-Planck-Institut für Plasmaphysik [15] |
| Thomson and charge-exchange profiles | digitised from the vector paths of the published figures, `records/thomson_profiles.json` |
| Multi-campaign OP1.2 / OP2 discharge archive | compiled from peer-reviewed W7-X publications [10, 12–14], `records/archived_waveforms.json` |
| `high_mirror_ref167` | IPP reference run `input.w7x_ref_167_12_12` |
| `op12a_*_mimic`, `op2_22ka`, `narrow_mirror` | OP1.2a and OP2 modelling tapers, `ORNL-Fusion/util-library` |
| `standard` | equal current in all five modular coil types, planar coils unpowered |

`low_iota`, `standard_iota` and `high_iota` are derived: the planar coil current placing the
edge transform on the 5/6, 5/5 and 5/4 chain is solved by bracketed secant iteration, each
step a converged free-boundary equilibrium. They sit in a separate registry from the sourced
currents. Every configuration carries its source in `src/w7x_twin/hardware/machine.py`.

## Subsystems and capabilities

- **3D MHD equilibria, total-field islands, and global stability**: free-boundary equilibria
  via [VMEC++](https://github.com/proximafusion/vmecpp) (`~3 s` at `mpol` 7, `ntor` 6,
  `ns` 25 → 51, `ftol` 10⁻¹¹ on per-circuit Biot-Savart response tables, plus CUDA
  `run_batch` support) and multi-region relaxed stepped-pressure equilibria via `SPEC` [7];
  ideal Mercier, Glasser-Greene-Johnson resistive interchange, 3D COBRAVMEC field-line
  ballooning, 3D `(m, n + k N_fp)`-coupled Fourier-Galerkin finite-element global ideal-MHD
  eigenmodes, shaped tearing `Δ'`, and modified-Rutherford `5/5` island healing
  (`mhd/diagnostics.py`); fourth-order Runge-Kutta field-line tracing, return-map axis
  location, Poincaré sections and wall connection lengths (`magnetics/fieldlines.py`); and
  converged volume Biot-Savart + virtual-casing finite-β plasma-current fields
  (`magnetics/plasma_response.py`).
- **Neoclassical drift-kinetics, gyrokinetic turbulence, heating, and bootstrap current**:
  native covariant Boozer coordinate transform, Nemov bounce-averaged effective ripple,
  downward block-Riccati Legendre-Fourier `D₁₁, D₃₁, D₃₃` solver across 12 surfaces × 14
  collisionalities × 7 `E_r` values and five configurations (reproducing MONKES [6] to
  `< 0.5 %`), Turkin radial `E_r` viscous diffusion, Landreman compressible-`E × B`
  monotone `D₁₁`, finite-β maximum-`J` `∇B` superbanana ion detrapping, speed-coupled
  Rosenbluth-Fokker-Planck + `Φ₁` impurity flux, and a simultaneous 4D `(θ_B, ζ_B, ξ, v)`
  `SFINCS`-style drift-kinetic matrix solver (`plasma/neoclassical.py`); anchor-free
  two-temperature shell-by-shell transport closed by the 720-run `stella` [8] growth-rate
  grid, 4-rung box-ladder nonlinear saturation, multi-configuration 5-`α₀` Boozer
  saturation scaling, nonlocal inner-core maximum-`J` turbulence spreading, and radial
  Waltz `E × B` shear quench (`plasma/transport.py`); Appleton-Hartree Hamiltonian X2/O2
  cyclotron ray tracing with Bornatici optical depth, Fisch-Boozer/Ohkawa ECCD, and
  collisional Boozer-Kuo-Petravic NBI fast-ion guiding-centre losses; and self-consistent
  Redl [4] and `D₃₁` bootstrap current with coupled toroidal-loop `L/R` diffusion
  (`plasma/current.py`).
- **3D island-divertor scrape-off layer and `H₂/H₂⁺` MAR neutrals**: five-plane traced
  target incidence (`2.60°` median), deskewed target heat-flux profiles, non-coronal Mavrin
  `radas` [9] Lengyel detachment, a 3D multi-tube radial-poloidal-parallel SOL solver with
  Neuhauser thermal-force carbon transport, and a traced stochastic-finger `5/5`
  island-mesh SOL carrying `E × B` field-reversal target asymmetry and two-species molecular
  `H₂` dissociation / `H₂(v), H₂⁺` Molecular Activated Recombination (`MAR`) Monte Carlo
  kinetic neutrals (`plasma/edge.py`).
- **Operational digital twin, tomography, and C99 real-time control**: as-built 22-circuit
  metrology substitution (`coilsdb`); eleven 3D forward synthetic diagnostics — diamagnetic
  loop, Rogowski coil, Pfirsch-Schlüter saddle loops, Module-2 double-pass `CO₂`
  interferometer, Module-5 42-channel Thomson chord, Module-3 18-chord Johann XICS `Ar XVII`
  fan, Module-4 32-channel X2 ECE radiometer, Module-3 360-chord Be-filtered SXR array,
  `4π` bolometer, sub-divertor/midplane ASDEX manometers, and IR thermography with HHF
  cooling-water calorimetry (`mhd/synthetic_diagnostics.py`, `diagnostics`); 5-DOF
  parametric and 26-DOF non-parametric Gaussian-Process 89-channel Bayesian MAP
  tomography (`reconstruct`); OP1.2 calibration and frozen-parameter blind OP2 HHF
  prediction (`campaign`); and a 32-snapshot 22-circuit 3D POD + Matérn-5/2
  `EquilibriumROM` (`0.860 mm` LOO LCFS RMSE, `0.126 ms/solve`), IEEE-754 CRC-32 UDP and
  seqlock `mmap` shared-memory CODAC bus (`records/archive.py`), `3.34 kHz` 4-state EKF,
  ISO C99-accelerated `1.46 kHz` 37-state 131-channel `RadialPDEKalmanTwin` with live ROM
  flux-surface geometry updates and two-rate `1.24 ms` `AsyncRealtimeTwinSupervisor`
  free-boundary CUDA VMEC++ anchoring (`mhd/control.py`, `mhd/_fast_control.c`,
  `934.0 ms` hot-restarted `ns = 51, ntheta = 30` GPU `NESTOR` solve), and
  observer-PI / receding-horizon plant-interlocked `ConstrainedStrikeMPC` (`assimilate`).

![Poincaré section of the vacuum field at the bean plane, showing the nested core, the island chain and the stochastic edge, with the VMEC boundary overlaid](docs/w7x_islands_standard.png)

![Connection length to the plasma vessel at the bean plane, on a logarithmic scale, with the vessel contour and the VMEC boundary overlaid](docs/w7x_connection_length_standard.png)

![Coil set with the computed last closed flux surface, rotational transform profile against the island resonances, flux-surface cross sections at the bean, intermediate and triangular planes, the mirror term along the axis, and the response to pressure](docs/w7x_twin_overview.png)

## Interactive 3D WebGL twin and playable first-person (`FPS`) mode

`artifact/w7x_twin3d.html` packages the 3D machine, the Greifswald Experimental Torus Hall,
and the 22-circuit Biot-Savart response tables into a self-contained browser page with zero
server dependencies:

- **Live 22-circuit 3D RK4 magnetics**: drive all seven superconducting circuits, `<β>`
  plasma-current response, and full-torus `n = 1` trim / `n = 2` control currents in real
  time; the browser contracts the 3D field grid, locates the return-map magnetic axis,
  traces Poincaré islands, 48-turn flux surfaces and divertor target strikes, plots `ι(r)`
  against `5/6`, `5/5` and `5/4`, and optionally synthesises derived two-tone island-lock
  audio. `artifact/check_page_numerics.py` verifies the JavaScript solver under `node`
  against Python (`6 of 6 agree`).
- **Playable First-Person (`FPS`) Walkthrough**: press **`G`** (or click `Enter FPS Walk (G)`)
  for pointer-lock `WASD` movement, sprinting (`Shift`), jumping (`Space`), crouching (`C`
  through the triangular-plane vessel bottleneck), **Mag-Lev Zero-G** flight (`V`), and
  **Noclip** (`N`), with instant teleports to the Mezzanine Catwalk & Module-1 Port Airlock
  (`1`), inside the Twisted Vacuum Vessel (`2`), and the Torus Hall Floor (`3`).
- **Interactive physics launchers & photo UV baking**: fire a **`[4]` `140 GHz` X2 Gyrotron
  Ray** (locating exact `|B| = 2.5007 T` cyclotron absorption), a **`[5]` `1.2 km/s`
  Cryo-`H₂` Pellet** (stretching into a `B`-aligned `H_α` ablation cloud in the core), or a
  **`[6]` `28`-turn RK4 Field-Line Tracer Dart** (reporting strike `L_c` or confined `ι`),
  and drag-and-drop any inspection photograph onto the window for specular-clamped
  projective UV baking onto the 3D vessel mesh.

## Installation

```bash
# Portable offline core + test suite (Windows, macOS, Linux)
python -m venv venv
pip install -e ".[test]"

# Linux / WSL2 with VMEC++ and simsopt free-boundary equilibrium solvers
venv/bin/pip install -e ".[solvers,cad,test]"
./run.sh -m w7x_twin prepare --finite-build --benchmarks
```

`pip install -e .` installs the portable package (`numpy>=2.0`, `scipy>=1.13`,
`matplotlib>=3.8`) on any OS; the `solvers` extra adds `vmecpp`, `simsopt`, `netCDF4` and
`h5py` where Linux wheels or builds are available. `prepare` downloads public machine
contours, verifies SHA-256 digests, applies the packaged CAD target-contour recut
(`records/pfc_recut.json`), builds the 22-circuit extended coils file, writes the
6120-filament finite-build set under `--finite-build`, and fetches the Koeberl MaxEnt 2023
Zenodo equilibrium benchmark under `--benchmarks`.

On Linux, `./run.sh` preloads MKL dispatch libraries when needed and sets `OMP_NUM_THREADS`
(set `W7X_TWIN_MKL_DIR=none` on non-MKL hosts); `./tools/build_cuda_vmecpp.sh` optionally
builds a unified `-DVMECPP_USE_CUDA=ON` wheel (`vmecpp.run`, `vmecpp.run_batch`, CUDA
Graphs, warp-packed `ntheta = 30` kernels, and GPU `NESTOR`), which `Twin.solve`,
`Twin.solve_batch` (`Twin.ensure_mgrid_file()`), and `control.AsyncRealtimeTwinSupervisor`
consume automatically. On all platforms the console entry point
`w7x-twin <command>` and `python -m w7x_twin <command>` invoke the same dispatcher, and
`W7X_TWIN_CACHE_DIR` redirects cached response tables, equilibria and the JIT-compiled C99
control kernel (`src/w7x_twin/mhd/_fast_control.c`). Full environment-variable and platform
details stand in [`USAGE.md`](USAGE.md).

## Quick CLI summary

Every command below accepts `w7x-twin <cmd>`, `python -m w7x_twin <cmd>`, or
`./run.sh -m w7x_twin <cmd>`. See [`USAGE.md`](USAGE.md) for arguments and output paths of
all forty-eight commands.

```bash
# Verification and record provenance
w7x-twin validate                # 39 published physics & twin benchmarks (non-zero on miss)
w7x-twin records                 # SHA-256 geometry & input-DAG audit across all 45 records

# Equilibrium, islands, and 3D MHD stability
w7x-twin equilibrium             # all nine configurations in the library
w7x-twin beta standard           # pressure ramp with hot restart
w7x-twin figure standard         # six-panel machine and equilibrium overview figure
w7x-twin islands standard        # Poincaré sections, island chains and connection lengths
w7x-twin response                # volume Biot-Savart + virtual-casing finite-beta field
w7x-twin winding                 # edge transform across admissible winding-pack layouts
w7x-twin stability               # Mercier, GGJ, 3D ballooning, 3D global MHD & tearing
w7x-twin ensemble                # 128-draw Sobol uncertainty intervals
w7x-twin koeberl                 # Koeberl MaxEnt 2023 equilibrium benchmark
w7x-twin spec                    # multi-region stepped-pressure SPEC scan (needs SPEC)
w7x-twin stepped                 # stepped-pressure 5/6 island solve (needs SPEC)

# Neoclassical, heating, current, turbulence, and transport
w7x-twin neoclassical            # native Boozer, Nemov ripple and 12-surface D_ij tables
w7x-twin transport               # drift-kinetic vs anomalous power-balance split
w7x-twin efield                  # ambipolar E_r roots with radial viscous diffusion
w7x-twin bootstrap               # Redl, D_31, L/R diffusion, Fokker-Planck & 4D audit
w7x-twin coupled 2 5 10          # coupled transport, bootstrap and VMEC++ power scan
w7x-twin density                 # particle balance, neutral source and pellet peaking
w7x-twin deposition              # X2/O2 rays, ECCD and collisional fast-ion wall losses
w7x-twin computed                # power balance closed on computed inputs
w7x-twin history                 # 20180919.033 waveform energy and current evolution
w7x-twin transient               # coupled n_e, T PDEs with two-point SOL edge closure
w7x-twin turbulence              # anchor-free two-temperature gas vs post-pellet balance
w7x-twin shear-quench            # radial Waltz ExB flow-shear quench

# Divertor exhaust, field errors, discharges, and operational digital twin
w7x-twin exhaust 5 0.02          # five-plane target heat load and Lengyel detachment
w7x-twin sol3d                   # 3D multi-tube & island-mesh SOL with H2/MAR neutrals
w7x-twin incidence 5             # 3D target-element surface incidence angles
w7x-twin strikes                 # strike attribution across the ten divertor units
w7x-twin migration               # bootstrap current to divertor strike-line migration
w7x-twin recycling               # neutral pressure and volumetric power/momentum losses
w7x-twin connection-length       # 60-turn bean-plane wall connection-length map
w7x-twin errorfield              # full-torus n = 1 error field and Sobol trim bound
w7x-twin symmetrise              # 1/1 trim and 2/2 control-coil load symmetrisation
w7x-twin trim-radius             # trim-coil mounting radius pinned against 1/1 scan
w7x-twin intrinsic               # intrinsic error field as single-module coil shifts
w7x-twin discharge               # comparison against 14 published W7-X programmes
w7x-twin profiles                # solved T_e, T_i profiles vs digitised Thomson/CXRS
w7x-twin coilsdb                 # 22-circuit metrology, Hex8 solid stress & HHF cooling
w7x-twin diagnostics             # 11-system 3D forward synthetic diagnostics vs archive
w7x-twin reconstruct             # 89-ch parametric & 26-DOF Gaussian-Process tomography
w7x-twin campaign                # OP1.2 calibration and blind withheld OP2 HHF prediction
w7x-twin assimilate              # 22-circuit ROM, C99 37-state PDE EKF, CODAC bus & MPC

# CAD geometry and the self-contained 3D WebGL / FPS twin
w7x-twin fetch --benchmarks      # download raw public contours and equilibrium benchmark
w7x-twin cad                     # B-rep CAD comparison against package contours
w7x-twin cut-contours            # recut PFC contours from local STEP solids
w7x-twin export-geometry         # geometry bundle for artifact/w7x_twin3d.html
w7x-twin export-field            # per-circuit, plasma and auxiliary 3D field bundle
w7x-twin page-error              # browser grid and RK4 tracer vs Python reference
python artifact/build_twin3d.py  # assemble artifact/w7x_twin3d.html
python artifact/check_page_numerics.py
```

### Python quickstart

```python
import numpy as np
from w7x_twin.mhd import control, diagnostics
from w7x_twin.mhd.equilibrium import SCAN, Scenario, Twin

# 1. Free-boundary 3D equilibrium & global ideal-MHD stability (requires `[solvers]`)
twin = Twin()
output = twin.solve(twin.state("standard", scenario=Scenario(peak_pressure_pa=5.0e4)), SCAN)
print(diagnostics.analyse(output))

# 2. Portable C99-accelerated 37-state radial PDE observer (>1.4 kHz, runs on any OS)
observer = control.RadialPDEKalmanTwin()
observer.predict(np.array([5.0, 0.0, 2.2, 0.0, 0.0]), dt_s=0.01)
print("C99 kernel:", control.compiled_c99_active(), "W [MJ]:", observer.stored_energy_mj())
```

## Module layout

```
src/w7x_twin/cli.py         48-command CLI dispatcher (`w7x-twin` / `python -m w7x_twin`)
src/w7x_twin/hardware/      machine.py circuits, coils files, configurations, epochs, the
                            geometry version and deposited energy; coils.py auxiliary sets,
                            CoilsDB / as-built substitution, 3D Timoshenko space-frame FEM,
                            Hex8 B-bar 3D continuum solid casing stress, Coulomb stick-slip
                            contact hysteresis and finite build; walls.py vessel, plasma-facing
                            components, HHF CuCrZr/CFC swirl-tube thermo-hydraulics and
                            Tong-75 CHF; cad.py CAD readers and CAD-constrained PnP /
                            multi-view photogrammetric baking
src/w7x_twin/magnetics/     field.py Biot-Savart integration, FilamentField, response tables,
                            interpolation and harmonic conventions; fieldlines.py RK4 tracing,
                            multi-plane divertor fans and connection lengths;
                            plasma_response.py volume Biot-Savart and virtual-casing plasma field
src/w7x_twin/mhd/           equilibrium.py free-boundary VMEC++ interface; diagnostics.py
                            derived quantities, Mercier, GGJ, tearing, 3D COBRAVMEC ballooning,
                            finite-beta island widths and 3D Fourier-coupled global ideal-MHD
                            eigenmodes; control.py & _fast_control.c 22-circuit sub-mm 3D
                            POD + Matérn-5/2 ROM, 4-state EKF, C99-accelerated 37-state 1D
                            radial transport-PDE Kalman observer and plant-interlock
                            ConstrainedStrikeMPC; synthetic_diagnostics.py 11-system 3D
                            forward diagnostic operators; stepped_pressure.py the SPEC interface
src/w7x_twin/plasma/        kinetics.py profiles and Mavrin radas carbon radiation; transport.py
                            power and particle balance, X2/O2 ray tracing, ECCD, collisional
                            fast ions, 5-alpha_0 Boozer ITG/TEM, multi-configuration saturation,
                            inner-core turbulence spreading and Waltz shear quench;
                            neoclassical.py native Boozer, Nemov ripple, downward block-Riccati
                            D_ij, Turkin radial E_r diffusion, Landreman compressible D_11,
                            finite-beta grad-B detrapping, speed-coupled Fokker-Planck, Phi_1
                            and 4D (theta_B, zeta_B, xi, v) drift-kinetic matrix solver;
                            current.py bootstrap, toroidal-loop L/R diffusion, coupled solve
                            and waveforms
src/w7x_twin/plasma/edge.py two-point closure, Lengyel radiation, 3D target incidence, wetted
                            area, recycling, 3D multi-tube SOL, traced stochastic-finger 5/5
                            island-mesh SOL with ExB drift asymmetry, and H_2 / H_2^+ MAR
                            Monte Carlo kinetic neutrals
src/w7x_twin/records/       programmes.py identified discharges, published quantities and
                            digitised profiles; archive.py ArchiveDB client, multi-campaign
                            waveforms, and binary IEEE-754 CRC-32 UDP / seqlock mmap
                            shared-memory CODAC control bus; pfc_recut.json CAD-cut target
                            contours; ensemble.py machine quantities as intervals
src/w7x_twin/analyses/      one module per subsystem (equilibrium, magnetics, plasma,
                            turbulence, exhaust, discharges, twin_ops, data), one entry point
                            per command; _common.py session-cached inputs, arguments, tables
                            and provenance-stamped record writing
artifact/                   twin3d.template.html WebGL + playable FPS & photogrammetry viewer
                            source; build_twin3d.py assembler; check_page_numerics.py Node.js
                            RK4 parity harness; w7x_twin3d.html self-contained 3D twin
tools/                      tessellate_cad.py meshes STEP releases, digitise_profiles.py reads
                            published vector plots, restamp_equivalent_geometry.py verifies
                            physical input equivalence, digest_results.py compiles DIGEST.md,
                            build_cuda_vmecpp.sh builds a unified CUDA VMEC++ wheel in /tmp
```

Two helper workers run in a dedicated external interpreter when invoked so neither DESC nor
CUDA `torch` becomes an import dependency of the core package:
`plasma/_effective_ripple_desc.py` and `magnetics/_biot_savart_gpu.py`.

## Verification

`w7x-twin validate` checks thirty-nine machine-readable physics, CAD, neoclassical,
exhaust, tomography, blind-campaign and real-time control entries against published values
and exits non-zero on any disagreement outside its stated band. `w7x-twin records` verifies
that all forty-five records under `results/` stand on the current geometry and input
digests. The identified-programme comparison (`w7x-twin discharge`) places 13 of 22 checks
inside the accuracy their sources support on the CAD-recut divertor contours (`34.6` and
`38.8 mm` strike-line widths inside the `20–40 mm` thermography band and `0.0196` implied
carbon inside its `±20 %` band); `results/discharges/reproduce_discharge.json` carries
every check and residual, `w7x-twin diagnostics` and `w7x-twin campaign` evaluate the
multi-campaign 3D diagnostic archive (`results/twin/synthetic_diagnostics.json`,
`results/twin/campaign_prediction.json`), and [`docs/physics.md`](docs/physics.md) carries
the full tables.

## Operational boundaries

- **Confinement closures**: the single-channel baseline (`transport`) is anchored to ISS04
  times a discharge's published enhancement (`1.4` default); the two-temperature
  shell-by-shell balance (`turbulence`, `profiles`, `diagnostics`, `campaign`) drops that
  anchor and computes both channels directly, returning `0.69` to `0.71` times ISS04 in
  flat-core gas-fuelled operation across `2` to `10 MW` and `1.06` to `1.40` times ISS04 on
  peaked post-pellet profiles.
- **Equilibrium topology**: VMEC++ assumes nested flux surfaces; islands and the stochastic
  edge live in the traced total field (`islands`, `response`, `sol3d`) and in the
  multi-region stepped-pressure `SPEC` solves (`spec`, `stepped`).
- **Offline-first institute interfaces**: IPP's internal `CoilsDBRest` and `ArchiveDB`
  hostnames resolve only inside IPP Greifswald; `w7x-twin` never contacts external hosts
  unless `W7X_TWIN_COILSDB_URL` or `W7X_TWIN_ARCHIVEDB_URL` is explicitly set, consuming
  local CoilsDB JSON dumps, `data/coils.w7x_asbuilt`, and `records/archived_waveforms.json`
  through identical schemas offline. Additional boundary notes stand in [`todo.md`](todo.md).

## References

1. J. Schilling, E. Guiraud, V. Siska, *VMEC++*, Proxima Fusion GmbH (2025),
   doi:10.5281/zenodo.14800158.
2. J. Geiger, C. D. Beidler, Y. Feng, H. Maaßberg, N. B. Marushchenko, Y. Turkin,
   *Physics in the magnetic configuration space of W7-X*, Plasma Phys. Control.
   Fusion **57**, 014004 (2015).
3. T. Rummel, K. Riße, J. Kißlinger, M. Köppen, F. Füllenbach, H. Neilson, T. Brown,
   S. Ramakrishnan, *The trim coils for the Wendelstein 7-X magnet system*, IEEE
   Trans. Appl. Supercond. (2012).
4. A. Redl, C. Angioni, E. Belli, O. Sauter, Phys. Plasmas **28**, 022502 (2021).
   The stellarator generalisation used here, parametrised by the symmetry helicity, is
   the implementation in simsopt.
5. M. Landreman et al., *SIMSOPT: A flexible framework for stellarator optimization*,
   J. Open Source Softw. **6**, 3525 (2021).
6. J. L. Velasco, I. Calvo, F. I. Parra, J. M. García-Regaña, *MONKES: a fast neoclassical
   code for the evaluation of neoclassical transport coefficients in stellarators*, Nucl.
   Fusion **64**, 076030 (2024).
7. S. R. Hudson et al., *Computation of multi-region relaxed magnetohydrodynamic
   equilibria*, Phys. Plasmas **19**, 112502 (2012). The stepped-pressure solve uses the
   SPEC implementation.
8. M. Barnes, F. I. Parra, M. Landreman, *stella: An operator-split, implicit-explicit
   delta-f gyrokinetic code for general magnetic field configurations*, J. Comput. Phys.
   **391**, 365 (2019).
9. A. A. Mavrin, *Radiative cooling rates for low-Z impurities*, Plasma Phys. Rep. **43**,
   1023 (2017). The carbon coefficients are taken from the `radas` distribution
   (Commonwealth Fusion Systems, MIT licence) rather than refitted.
10. T. Klinger et al., *Overview of first Wendelstein 7-X high-performance operation*,
    Nucl. Fusion **59**, 112004 (2019). The source of every published quantity the
    identified programmes are compared against.
11. P. C. Stangeby, *The Plasma Boundary of Magnetic Fusion Devices*, IoP (2000). The
    two-point model, its extension to volumetric loss, and the Lengyel integral.
12. D. Bold, F. Reimold, H. Niemann, Y. Gao, M. Jakubowski, C. Killer, V. R. Winters,
    *Parametrisation of target heat flux distribution and study of transport parameters
    for boundary modelling in W7-X*, arXiv:2201.06341. The measured strike-line width and
    the cross-field transport that reproduces it.
13. *Compensation of 1/1 and 2/2 error field in Wendelstein 7-X via divertor heat load
    symmetrization*, Nucl. Fusion, doi:10.1088/1741-4326/ae738e. The measured corrections
    for both harmonics, in both field senses.
14. S. A. Bozhenkov et al., *High-performance plasmas after pellet injections in
    Wendelstein 7-X*, Nucl. Fusion **60**, 066011 (2020). The pellet programmes, the
    core neoclassical fractions, and the profiles digitised from its figures.
15. Max-Planck-Institut für Plasmaphysik, *Wendelstein 7-X CAD models*,
    CATPRT-088621 through 088633, and the winding-pack engineering model.
