# Usage guide

Operational reference for `w7x-twin`: installation across Windows, macOS and Linux,
offline-by-default data preparation, all forty-eight command-line entry points, the
interactive WebGL digital twin and playable first-person (`FPS`) walkthrough,
CAD-constrained photogrammetry, and programmatic Python API recipes. Topic-by-topic
derivations and benchmark tables stand in [`docs/physics.md`](docs/physics.md); every
computed scalar and array summary stands in [`results/DIGEST.md`](results/DIGEST.md).

---

## 1. Installation and platform matrix

`w7x-twin` separates its portable physics, field-line, synthetic-diagnostic, real-time
control, photogrammetry and test stack from platform-bound equilibrium extensions so the
package installs and runs offline on Windows, macOS and Linux alike.

```bash
# Portable core (Windows, macOS, Linux — field tracing, native 12-surface & 4D neoclassical,
# two-temperature turbulence & 3D SOL closures, 11-system synthetic diagnostics, 22-circuit
# EquilibriumROM, C99/NumPy 37-state PDE observer, MPC, CODAC IPC, photogrammetry, 3D viewer)
python -m venv venv
pip install -e ".[test]"

# Linux / WSL2 full free-boundary equilibrium & CAD meshing stack
venv/bin/pip install -e ".[solvers,cad,test]"

# CUDA Biot-Savart plasma-response acceleration
venv/bin/pip install -e ".[all]"
```

| Extra | Packages | Unlocked capabilities |
|---|---|---|
| *(core)* | `numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8` | 22-circuit RK4 field-line tracing, Poincaré & strike maps, native Boozer/Nemov/block-Riccati & 4D drift-kinetics, two-temperature power & particle balance, 3D multi-tube & stochastic-finger `H₂/H₂⁺` MAR SOL, `Hex8` solid & Timoshenko coil-casing FEM, HHF swirl-tube thermo-hydraulics, 11 forward synthetic diagnostics, 22-circuit `EquilibriumROM`, 4-state EKF & 37-state `RadialPDEKalmanTwin`, `ConstrainedStrikeMPC`, binary CODAC `mmap`/UDP bus, CAD-constrained `PnP`/photogrammetry, `artifact/w7x_twin3d.html` assembly, and the `pytest` suite |
| `solvers` | `vmecpp`, `simsopt==1.10.6`, `netCDF4`, `h5py` | Free-boundary 3D VMEC++ equilibria (`equilibrium`, `beta`, `coupled`, `reconstruct`, `campaign`, `ensemble`, `winding`) and `simsopt` finite-build verification |
| `cad` | `gmsh>=4.12`, `PyMuPDF>=1.24` | Raw IPP `CATPRT` STEP tessellation (`tools/tessellate_cad.py`) and vector-figure profile digitisation (`tools/digitise_profiles.py`) |
| `gpu` | `torch>=2.2` | Device-resident 1.92M-element CUDA Biot-Savart volume plasma-response integration (`magnetics/_biot_savart_gpu.py`) |
| `test` | `pytest>=8.0` | Automated unit, regression, numerical-parity and record-provenance suite |

### Compiled ISO C99 real-time kernel and VMEC++ CUDA integration

On first call to the 37-state radial transport-PDE observer (`w7x_twin.mhd.control`), the
package searches `PATH` for `gcc` or `clang` and compiles `src/w7x_twin/mhd/_fast_control.c`
(`-O3 -march=native`) into a local shared library (`.so` / `.dll`), executing the
38-trajectory implicit backward-Euler PDE Jacobian in `~140 µs` (`>1.4 kHz` full
131-channel EKF update rate). Hosts without a C compiler execute the bit-compatible
vectorised NumPy solver automatically.

On Linux / WSL2 hosts with an NVIDIA GPU (`>= sm_70`, CUDA toolkit `>= 12.6`),
`./tools/build_cuda_vmecpp.sh` builds a unified `-DVMECPP_USE_CUDA=ON` wheel combining the
device-resident MHD iteration body, `vmecpp.run_batch`, CUDA Graph segment replay and
warp-packed poloidal/radial-pair kernels, and GPU `NESTOR` free-boundary solver in an
ephemeral temporary directory without modifying any upstream branch. `Twin` auto-detects
`vmecpp.has_cuda()` and `vmecpp.run_batch` (`equilibrium.cuda_capabilities()`), sets
`ntheta = 30` (`nThetaReduced = 16` warp packing) alongside even `ns - 1` radial pairs,
exports its cached Biot-Savart response table as a VMEC++ NetCDF `mgrid` file
(`Twin.ensure_mgrid_file()`), warm-seeds LCFS/axis modes for `Twin.solve_batch(...)` across
tomography, bootstrap Jacobians and 32-snapshot ROM builds (`1494.9 ms/eq` across a 6-slot
distinct free-boundary W7-X batch on `sm_86`), and runs two-rate non-blocking supervisory
free-boundary anchoring through `control.AsyncRealtimeTwinSupervisor` (`1.24 ms` fast tick
paired with `934.0 ms` hot-restarted `ns = 51, ntheta = 30` GPU `NESTOR` updates — `1.77×`
faster than host `NESTOR` at `1.96 × 10⁻¹⁴` `wb` parity).

### Environment variables

All network services are disabled by default; `w7x-twin` runs completely offline against
packaged machine geometry, calibrated metrology (`data/coils.w7x_asbuilt`), and the
multi-campaign waveform archive (`src/w7x_twin/records/archived_waveforms.json`).

| Variable | Default | Purpose |
|---|---|---|
| `W7X_TWIN_CACHE_DIR` | `cache` | Directory for cached Biot-Savart response tables (`.npz`), converged VMEC++ equilibria (`.pkl`), traced SOL fans, and the compiled C99 control kernel |
| `W7X_TWIN_MKL_DIR` | auto-detected (`run.sh`) | Directory holding `libmkl_def.so` / `libmkl_avx2.so` for `LD_PRELOAD` on Linux (`none` disables preloading) |
| `W7X_TWIN_PYTHON` | `venv/bin/python` | Interpreter invoked by `./run.sh` |
| `W7X_TWIN_SPEC` | `/usr/local/bin/xspec` | Stepped-pressure equilibrium solver binary for `spec` and `stepped` |
| `W7X_TWIN_STELLA` | `/usr/local/bin/stella` | Gyrokinetic flux-tube binary for `gyrokinetic`, `growth-rate-grid`, and `saturation` |
| `W7X_TWIN_GPU_PYTHON` | active interpreter | Interpreter carrying CUDA `torch` for `magnetics/_biot_savart_gpu.py` |
| `W7X_TWIN_COILSDB_URL` | *(unset — offline)* | Opt-in live HTTP endpoint or SSH-tunnel URL for IPP `CoilsDBRest` polyline queries |
| `W7X_TWIN_ARCHIVEDB_URL` | *(unset — offline)* | Opt-in live HTTP endpoint or SSH-tunnel URL for IPP `ArchiveDB` signal streams |

---

## 2. Quickstart and provenance gates

Commands may be invoked through the installed `w7x-twin` console script, through
`python -m w7x_twin`, or on Linux with MKL preloading through `./run.sh -m w7x_twin`:

```bash
# 1. Fetch public coils/vessel/PFC inputs, apply CAD target recut, build 22-circuit & 6120-turn coils
w7x-twin prepare --finite-build --benchmarks

# 2. Verify all 39 physics & geometry benchmarks against published W7-X measurements
w7x-twin validate

# 3. Audit SHA-256 geometry & upstream input-DAG provenance across all 45 stored records
w7x-twin records

# 4. Run the full offline test suite (Windows, macOS, Linux)
pytest -q

# 5. Refresh the single-file scalar/array digest of results/
python tools/digest_results.py
```

---

## 3. Complete CLI command reference (48 commands)

`w7x-twin --help` lists every registered subcommand. Positional arguments below are
optional and show their defaults in brackets.

### Preparation, CAD, and provenance (`analyses/data.py`)

| Command | Arguments | Output record / artifact | Description |
|---|---|---|---|
| `fetch` | `[--benchmarks]` | `data/*` | Download public W7-X coil, axis, vessel and PFC contours (plus Zenodo 8095035 Koeberl benchmark under `--benchmarks`) and verify SHA-256 digests |
| `prepare` | `[--finite-build] [--benchmarks]` | `data/coils.w7x_full`, `data/coils.w7x_packcad` | Run `fetch`, apply packaged CAD target-contour recut (`records/pfc_recut.json`), and build 22-circuit and 6120-filament MAKEGRID coil files |
| `cad` | — | `results/hardware/cad_geometry.json` | Compare coil filaments, winding-pack bricks, mounting radius, vessel and PFC contours against IPP `CATPRT-088621`–`088633` STEP solids |
| `cut-contours` | — | `data/pfc/*` | Recut divertor and baffle poloidal contours directly from local `data/cad/*.stp` solids |
| `validate` | — | `results/validation.json` | Check 39 machine, magnetic, neoclassical, stability, exhaust and twin quantities against published bands (exits non-zero on any miss) |
| `records` | — | stdout + exit code | Verify every JSON record under `results/` against current geometry part hashes and `reads` dependency digests |
| `export-geometry` | — | `results/magnetics/w7x_geometry.json` | Export 85 coil polylines, vessel, 100 PFC instances and reference field lines for the 3D viewer |
| `export-field` | — | `results/magnetics/w7x_field.json` | Export decimated `[2, 2, 2]` per-circuit superconducting, finite-β plasma and full-torus auxiliary Biot-Savart response tables |
| `page-error` | — | `results/archive/page_tracer_error.json` | Measure browser-grid decimation and RK4 tracer error against the Python reference tracer |

### Equilibrium, islands, and MHD stability (`analyses/equilibrium.py`, `analyses/magnetics.py`)

| Command | Arguments | Output record / artifact | Description |
|---|---|---|---|
| `equilibrium` | — | `results/equilibrium/config_survey.json` | Solve free-boundary equilibria across all nine configurations (`standard`, `high_mirror_ref167`, `narrow_mirror`, `op12a_*_mimic`, `op2_22ka`, `low_iota`, `standard_iota`, `high_iota`) |
| `beta` | `[config=standard]` | `results/equilibrium/beta_scan_<config>.json` | Pressure ramp with hot restart, tracking Shafranov shift, magnetic well deepening and `<β>` |
| `figure` | `[config=standard]` | `docs/w7x_twin_overview.png` | Render the six-panel machine, LCFS, `ι(s)`, cross-section, mirror and finite-β overview figure |
| `islands` | `[config=standard]` | `results/equilibrium/islands_<config>.json`, `docs/w7x_islands_<config>.png` | Trace Poincaré sections, locate `5/5`, `5/6` or `5/4` island chains and wall connection lengths |
| `connection-length` | `[config=standard]` | `results/exhaust/connection_length.json`, `docs/w7x_connection_length_standard.png` | Trace 2D bean-plane wall-to-wall connection-length map over 60 toroidal turns (`300` field periods) |
| `response` | — | `results/magnetics/plasma_response.json`, `docs/w7x_plasma_response_beta1p05.png` | Converge volume Biot-Savart + virtual-casing finite-β plasma field and trace total-field island width |
| `winding` | — | `results/equilibrium/winding_pack.json` | Scan edge rotational transform across all admissible 108-turn non-planar and 36-turn planar winding-pack layouts |
| `stability` | — | `results/equilibrium/stability_limits.json` | Evaluate ideal Mercier, Glasser-Greene-Johnson resistive interchange, 3D COBRAVMEC field-line ballooning, 3D `(m, n ± N_fp)`-coupled Fourier global ideal-MHD eigenmodes, shaped tearing `Δ'`, and modified-Rutherford `5/5` island healing |
| `ensemble` | — | `results/equilibrium/ensemble.json` | Propagate 128 Sobol draws over coil-current (`0.1 %`), temperature (`5 %`) and heating (`5 %`) tolerances through VMEC++, transport and bootstrap |
| `koeberl` | — | `results/benchmarks/koeberl.json` | Reproduce the Koeberl et al. (MaxEnt 2023, Zenodo 8095035) Bayesian equilibrium benchmark |
| `spec` | — | `results/equilibrium/spec.json` | Run multi-region relaxed MHD (`SPEC`) with noble-transform bracketing versus resonant interfaces |
| `stepped` | — | `results/equilibrium/island_equilibrium.json` | Solve stepped-pressure `5/6` island equilibrium and measure its locked winding plateau |

### Neoclassical, heating, current, and transport (`analyses/plasma.py`, `analyses/turbulence.py`)

| Command | Arguments | Output record / artifact | Description |
|---|---|---|---|
| `neoclassical` | `[config\|library]` | `results/neoclassical/neoclassical_<config>.json` | Native Boozer transform, Nemov bounce-averaged `ε_eff`, and downward block-Riccati `D₁₁, D₃₁, D₃₃` scan across 12 surfaces × 14 collisionalities × 7 `E_r` values |
| `transport` | — | `results/plasma/transport.json` | Steady-state power balance split into computed drift-kinetic neoclassical and anomalous channels |
| `efield` | — | `results/plasma/ambipolar_field.json` | Solve ion-root and core electron-root ambipolar `E_r(s)` with Turkin radial viscous diffusion |
| `bootstrap` | — | `results/plasma/bootstrap_routes.json` | Self-consistent Redl vs 12-surface `D₃₁` bootstrap current, toroidal-loop `L/R` diffusion, speed-coupled Fokker-Planck + `Φ₁`, and 4D `(θ_B, ζ_B, ξ, v)` `SFINCS`-style matrix audit (`1470` unknowns on `s = 0.25`) |
| `coupled` | `[P_MW ... = 2 5 10]` | `results/plasma/coupled_solve.json` | Outer fixed-point iteration coupling power balance, self-consistent bootstrap current and free-boundary VMEC++ |
| `density` | — | `results/plasma/solved_density.json` | Particle balance with calibrated inward pinch, neutral ionisation source placement and time-dependent pellet peaking |
| `deposition` | — | `results/plasma/deposition.json` | Cold-plasma Appleton-Hartree Hamiltonian X2/O2 ray tracing with Bornatici optical depth, Fisch-Boozer/Ohkawa ECCD, and collisional Boozer-Kuo-Petravic NBI guiding-centre wall losses |
| `computed` | — | `results/plasma/computed.json` | Close power balance sequentially and simultaneously on computed ray/NBI deposition, particle-balance density, ambipolar `E_r` and turbulent diffusivity |
| `transient` | — | `results/plasma/transient_discharge.json` | March coupled `n_e(r, t)` and `T(r, t)` conservation PDEs with the two-point divertor SOL closing the pedestal at every step |
| `gyrokinetic` | — | `results/turbulence/gyrokinetic.json` | Run linear `stella` 5-field-period flux-tube wavenumber and gradient scans (`ITG` vs `TEM` branch separation) |
| `growth-rate-grid` | — | `results/turbulence/growth_rate_grid.json` | Solve 720-run `(s, a/L_T, a/L_n, k_y)` linear `stella` table across `standard` and `high_mirror_ref167` |
| `saturation` | — | `results/turbulence/mixing_length_constant.json` | Measure nonlinear `stella` saturated ion/electron heat-flux curves and `24×16` → `108×72` perpendicular box-ladder convergence |
| `turbulence` | — | `results/plasma/turbulent_transport.json` | Two-temperature shell-by-shell power balance with zero ISS04 anchor across flat gas-fuelled (`0.69–0.71 × ISS04`) and peaked post-pellet (`1.06 × ISS04`) regimes |
| `shear-quench` | — | `results/turbulence/shear_quench.json` | Calibrate radial Waltz `r(s)|ι(s)|/R₀` `E × B` flow-shear quench from imposed-shear `stella` runs |

### Divertor exhaust, field errors, and identified discharges (`analyses/exhaust.py`, `analyses/discharges.py`)

| Command | Arguments | Output record / artifact | Description |
|---|---|---|---|
| `exhaust` | `[P_MW=5] [f_C=0]` | `results/exhaust/heat_flux.json` | Five-plane traced divertor load, wetted area, deskewed target arc profile, non-coronal Lengyel detachment and 64-draw uncertainty intervals |
| `incidence` | `[P_MW=5]` | `results/exhaust/target_incidence.json` | Compare 3D target-element surface incidence (`2.60°` median) against swept-contour poloidal normals (`17.03°`) |
| `strikes` | — | `results/exhaust/strikes.json` | Attribute 60-line five-module launch fan across the 10 upper/lower divertor units (`1u`–`5l`) |
| `migration` | — | `results/exhaust/strike_line_migration.json` | End-to-end bootstrap current → finite-β volume plasma field → target strike-line migration (`+121.6 mm` at `12.9 kA`) |
| `recycling` | — | `results/exhaust/recycling_pressure.json` | Franck-Condon neutral mean free path, sub-divertor pressure and volumetric power/momentum loss across density ramp |
| `sol3d` | — | `results/exhaust/sol_3d.json` | 3D multi-tube SOL balance plus traced stochastic-finger `5/5` island-mesh SOL with `E × B` target asymmetry and two-species `H₂/H₂⁺` MAR Monte Carlo neutrals |
| `errorfield` | — | `results/magnetics/error_field.json` | Full-torus `n = 1` error-field divertor module load imbalance and 7-parameter Sobol trim-coil sensitivity |
| `symmetrise` | — | `results/discharges/symmetrise.json` | Forward and reversed-field `1/1` trim and `2/2` control-coil divertor heat-load symmetrisation |
| `trim-radius` | — | `results/discharges/trim_radius.json` | Pin trim-coil mounting radius (`7.570 m` CAD vs `7.000–7.690 m` magnetic calibration) |
| `intrinsic` | — | `results/discharges/intrinsic_error_field.json` | Decompose intrinsic `1/1` and `2/2` field error across five single-module superconducting coil rigid shifts/tilts |
| `discharge` | — | `results/discharges/reproduce_discharge.json` | Hold forward equilibrium, transport, neoclassical share and CAD-recut exhaust checks against 14 published OP1.1/OP1.2 programmes |
| `profiles` | — | `results/discharges/profile_residuals.json` | Compare anchor-free two-temperature `T_e(ρ), T_i(ρ)` solutions against digitised Bozhenkov gas (`20180920.017`) and pellet (`20181016.037`) Thomson/CXRS profiles |
| `history` | — | `results/discharges/discharge_history.json` | Advance stored energy and toroidal `L/R` current through `20180919.033`'s ECRH → NBI step waveform |

### Operational digital twin (`analyses/twin_ops.py`)

| Command | Arguments | Output record / artifact | Description |
|---|---|---|---|
| `coilsdb` | `[dump.json]` | `data/coils.w7x_asbuilt`, `results/hardware/coilsdb_substitution.json` | Build 22-circuit measured/as-built MAKEGRID coil set (`b₁₁ = 5.17e-5`, `b₂₂ = 5.18e-5`), verify OP2.2 trim+control compensation, and solve 3D Timoshenko frame deflections, `Hex8` B-bar 3D solid `316LN` casing/flange von Mises stresses (`57.0 MPa` body, `54.3 MPa` flange, `13.15×` `4.2 K` yield margin), Coulomb pad stick-slip hysteresis (`114.1 µm`), and HHF `CuCrZr`/`CFC` swirl-tube Tong-75 CHF safety margins (`10.38×` / `4.18×`) |
| `diagnostics` | — | `results/twin/synthetic_diagnostics.json` | Evaluate 11 installed 3D synthetic diagnostics (diamagnetic, Rogowski, saddle, `CO₂` interferometer, 42-ch Thomson, 18-ch Johann XICS, 32-ch X2 ECE, 360-ch Be SXR, `4π` bolometer, ASDEX manometers, IR thermography + HHF calorimetry) across all 8 archived OP1.2/OP2 shots (`32 of 32` channels within band) |
| `reconstruct` | — | `results/twin/equilibrium_reconstruction.json` | Invert 89 3D diagnostic channels on Minerva `20171108.040` by 5-DOF parametric (`χ²/dof = 0.136`) and 26-DOF non-parametric Gaussian-Process (`χ²/dof = 0.175`) MAP Gauss-Newton tomography, plus Koeberl MaxEnt 2023 (`0.29 mm` axis match) |
| `campaign` | — | `results/twin/campaign_prediction.json` | Calibrate order-unity turbulence, ITB and loop-inductance scales on OP1.2a/b (`epoch=tdu`), freeze all parameters, and evaluate blind predictions on withheld OP2.1/OP2.2 HHF shots |
| `assimilate` | — | `results/twin/realtime_assimilation.json` | Train 32-snapshot 22-circuit `EquilibriumROM` (`0.860 mm` LOO LCFS RMSE, `0.126 ms/solve`), benchmark binary CRC-32 `mmap`/UDP CODAC IPC, run `3.34 kHz` 4-state EKF and C99-accelerated `1.46 kHz` 37-state 131-channel `RadialPDEKalmanTwin` with live ROM geometry coupling, benchmark two-rate `1.24 ms` `AsyncRealtimeTwinSupervisor` with live CUDA VMEC++ anchoring, and execute 60 s observer-PI (`75×`) and plant-interlocked `ConstrainedStrikeMPC` (`39×`) strike-line control |

---

## 4. Interactive 3D WebGL twin, playable FPS walkthrough, and photogrammetry

`artifact/w7x_twin3d.html` is a zero-server, self-contained single-file WebGL application
embedding Three.js, all 85 superconducting/trim/control coil polylines, the plasma vessel,
100 `CFC` divertor and baffle units, the IPP Greifswald Experimental Torus Hall, and the
per-circuit 3D Biot-Savart magnetic response tables. Open `artifact/w7x_twin3d.html`
directly in any modern desktop browser (`file://` or static HTTP).

### Rebuilding and verifying the 3D page

```bash
w7x-twin export-geometry
w7x-twin export-field
w7x-twin page-error
python artifact/build_twin3d.py
python artifact/check_page_numerics.py
```

`artifact/check_page_numerics.py` extracts the JavaScript field contraction, RK4 integrator
and fixed-point magnetic-axis solver from `artifact/twin3d.template.html`, executes them
under `node` against `results/magnetics/w7x_field.json`, and verifies micrometre axis
agreement and `10⁻⁷` winding-number parity (`6 of 6 agree`).

### Orbit inspection controls

- **Left-drag / Right-drag (`Shift`-drag) / Mouse wheel**: orbit, pan and zoom around the torus.
- **`Space` / `F`**: toggle slow continuous rotation / re-frame the machine beside the left control rail.
- **Left control rail**: select configuration presets or drive all seven superconducting circuits (`npc1`–`npc5`, `pca`, `pcb`), plasma `<β>` (`0–3 %`), and full-torus `n = 1` trim / `n = 2` control currents; every slider change recomputes the 3D vector sum, relocates the magnetic axis, updates live Poincaré islands, target strikes and 48-turn flux surfaces, and redraws the `ι(r)` resonance profile.
- **Cutaway & sound**: open a variable-angle toroidal cutaway wedge (`0°–240°`) or enable the derived two-oscillator magnetic pitch monitor (`f₀ ∝ |B_axis|`, `f₁ = ι_edge f₀`).

### Playable First-Person (`FPS`) walkthrough and physics launchers

Press **`G`** (or click **`Enter FPS Walk (G)`** in the left rail) and click the 3D canvas
to engage pointer lock. The viewer transitions to a metric Z-up first-person simulation
inside the `R = 14.5 m` Greifswald Experimental Torus Hall, helical access stairs, `360°`
mezzanine catwalk, Module-1 equatorial man-access port airlock, and the `60`-cut twisted
interior of the W7-X vacuum chamber.

| Key / Input | Action |
|---|---|
| `G` / `Esc` | Enter or exit First-Person Walkthrough mode |
| `1` | Teleport to Mezzanine Catwalk outside the Module-1 Port Airlock (`R = 9.45 m`) |
| `2` | Teleport inside the Twisted Vacuum Vessel on the `CFC` divertor floor (`R = 5.78 m`, crouched) |
| `3` | Teleport to the Greifswald Experimental Torus Hall Floor (`R = 11.6 m, Z = −3.6 m`) |
| `W A S D` / Arrows | Walk (`3.6 m/s`), or fly 3D look-vector in Mag-Lev / Noclip modes |
| `Shift` | Sprint (`6.8 m/s`) |
| `Space` | Jump under gravity (`9.81 m/s²`), or ascend in Mag-Lev / Noclip |
| `C` | Toggle crouch (`0.92 m` eye height to duck through the narrow triangular-plane vessel pinch; descend in Mag-Lev / Noclip with `C` or `Left Ctrl`) |
| `V` | Toggle **Mag-Lev Zero-G** flight inside the hall and vacuum chamber |
| `N` | Toggle **Noclip** (fly freely through cryostat shells, superconducting coils and vessel walls) |
| `4` / `5` / `6` / `Q` / Wheel | Select active physics launcher (`4` X2 Ray, `5` Cryo `H₂` Pellet, `6` RK4 Field-Line Dart) |
| `Left-Click` | Fire active physics launcher into the live 3D magnetic field `B(R, φ, Z)` |

The live HUD reports current facility zone (`GREIFSWALD TORUS HALL`, `PORT AIRLOCK /
CRYOSTAT`, or `IN-VESSEL VACUUM CHAMBER`), module (`1–5`), cylindrical coordinates
`(R, φ, Z)`, interpolated local magnetic field magnitude `|B(x)|` and distance from the
`140 GHz` X2 resonance (`ΔB_X2 = |B| − 2.5007 T`), and shot telemetry from the three
physics launchers:

1. **`[4] 140 GHz X2 Gyrotron Ray`**: marches a cold-plasma refractive beam from the muzzle through `B(R, φ, Z)` and triggers an orange cyclotron absorption burst where the sightline crosses `|B| = 2.5007 T` inside the plasma vessel.
2. **`[5] Cryo H2 Pellet (1.2 km/s)`**: fires a ballistic cryogenic hydrogen sphere that ablates upon entering the nested plasma core, stretching along the local 3D magnetic field vector `B(x)` into an aligned `H_α` emission cloud.
3. **`[6] Field-Line Tracer Dart`**: seeds a live `28`-turn fourth-order Runge-Kutta trace at the first in-vessel grid point along the aim ray, launching a glowing magnetic comet along the field line and reporting either the wall/divertor connection length `L_c` at strike or the confined flux-tube rotational transform `ι`.

### Drag-and-drop and programmatic CAD-constrained photogrammetry

Unconstrained structure-from-motion fails inside a stellarator vessel because `316LN`
stainless steel is specular, five-fold modular periodicity aliases SIFT/ORB descriptors
across modules, and narrow endoscopic ports starve multi-view baselines. `w7x-twin` solves
this by anchoring photography directly to the millimetre-accurate `CATPRT` B-rep/contour
geometry:

- **In-browser localized camera-frustum projective decal**: drag a high-resolution inspection photograph (`≥ 640×480 px`; low-resolution images are rejected) onto `artifact/w7x_twin3d.html` to projectively register a localized `(n · v)²`-feathered decal strictly onto front-facing visible CAD facets (`cos θ ≥ 0.36`, `z ≤ 6.5 m`) inside the active camera frustum without global texture tiling (`clear` removes all projective decals).
- **Python multi-view `PnP`, triangulation, and quality-gated bake API (`w7x_twin.hardware.cad`)**: register 2D photographs against 3D CAD fiducials via Hartley-normalised 12-parameter DLT + `SO(3)` SVD projection + `SE(3)` Lie-algebra Gauss-Newton refinement, reject views exceeding the reprojection RMSE or resolution floor, triangulate out-of-CAD port/harness landmarks across `M ≥ 2` views, and fuse multi-view RGB radiance with `(n · v)²` grazing-glare suppression and tangent-space normal extraction.

---

## 5. Programmatic Python API recipes

### Free-boundary equilibrium and 3D global MHD stability (`solvers` extra)

```python
from w7x_twin.mhd.equilibrium import SCAN, Scenario, Twin
from w7x_twin.mhd import diagnostics

twin = Twin()
eq = twin.solve(twin.state("standard", scenario=Scenario(peak_pressure_pa=5.0e4)), SCAN)
summary = diagnostics.analyse(eq)
mode_n1 = diagnostics.solve_3d_global_mhd_eigenmodes(eq.wout, n_family=1)
print(f"<beta>={summary.beta_total:.4f}, iota_edge={summary.iota_edge:.5f}, "
      f"n=1 omega^2/omega_A^2={mode_n1.omega_sq_alfven:.5f} (unstable={mode_n1.unstable})")
```

### Native 4D SFINCS-style drift-kinetics and 3D `Hex8` solid coil-casing stress (portable core)

```python
import numpy as np
from w7x_twin.hardware import coils, machine, walls
from w7x_twin.plasma import neoclassical

# 1. 3D 8-node Hex8 B-bar continuum solid 316LN casing & bolted flange stress + HHF cooling
coil_set = machine.load_coils("data/coils.w7x")
flat_fils = [np.asarray(f, float) for grp in coil_set.filaments for f in grp]
curr_70 = np.array([12883.0 * float(coil_set.file_currents[i])
                    for i, grp in enumerate(coil_set.filaments) for _ in grp])
stress = coils.solve_coil_casing_solid_3d(flat_fils, curr_70, coil_index=0, circuit_key="npc1")
hhf = walls.solve_divertor_hydraulics(peak_heat_flux_w_m2=10.0e6, total_divertor_power_w=5.5e6)
print(f"NPC1 casing={stress.casing_von_mises_peak_mpa:.1f} MPa, "
      f"flange={stress.flange_von_mises_peak_mpa:.1f} MPa, CHF margin={hhf.chf_safety_margin:.2f}x")

# 2. Simultaneous 4D (theta_B, zeta_B, xi, v) speed-coupled drift-kinetic matrix solver
booz_s025 = {
    "nfp": 5, "iota": 0.875, "b00": 2.42,
    "xm_b": np.array([0, 0, 1, 1]), "xn_b": np.array([0, 5, 0, 5]),
    "bmnc_b": np.array([2.42, 0.09, -0.14, -0.09]),
    "rmajor": 5.515, "aminor": 0.491, "s": 0.25,
}
dk4d = neoclassical.solve_4d_drift_kinetic_surface(
    booz_s025, species="ion", density_m3=6.5e19, temperature_ev=2200.0,
    dln_n_dr=-1.4, dln_t_dr=-3.2, radial_field_v_m=-8500.0,
)
print(f"4D matrix dim={dk4d.matrix_dimension}, chi_4d={dk4d.effective_chi_4d_m2_s:.4f} m^2/s")
```

### Real-time C99-accelerated 37-state PDE observer, binary CODAC ring, and CAD photogrammetry (portable core)

```python
import numpy as np
from w7x_twin.hardware import cad
from w7x_twin.mhd import control
from w7x_twin.records import archive

# 1. C99-accelerated 37-state radial transport-PDE Kalman observer (>1.4 kHz)
obs = control.RadialPDEKalmanTwin()
act = np.array([5.0, 0.0, 2.2, 0.0, 0.0])  # [P_ecrh_MW, P_nbi_MW, gas, pellet, I_eccd_kA]
obs.predict(act, dt_s=0.01)
y_syn = obs.observe(obs.x)
obs.update(
    ece_te_kev=(y_syn["ece_te_kev"], 0.08),
    interferometer_19m2=(y_syn["interferometer_19m2"], 0.16),
    diamagnetic_flux_mwb=(y_syn["diamagnetic_flux_mwb"], 0.05),
    rogowski_current_ka=(y_syn["rogowski_current_ka"], 0.18),
)
print(f"C99 active={control.compiled_c99_active()}, W={obs.stored_energy_mj():.3f} MJ")

# 2. Seqlock mmap CODAC actuator/sensor IPC frame round-trip
with archive.CODACSharedMemoryRing(frame_bytes=archive.ACTUATOR_FRAME_BYTES) as ring:
    frame = archive.CODACActuatorFrame(timestamp_ns=10_000_000, sequence=1, ecrh_power_w=5.0e6)
    ring.publish_raw(frame.pack())
    decoded = archive.CODACActuatorFrame.unpack(ring.read_latest_raw())

# 3. CAD-constrained PnP camera registration from >=6 3D STEP fiducials
K = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]])
fiducials_3d = np.array([[5.95, 0.0, -0.4], [6.15, 0.2, -0.1], [6.10, -0.2, 0.2],
                         [5.85, 0.3, 0.4], [5.75, -0.3, -0.3], [6.05, 0.0, 0.45]])
true_pose = cad.CameraPose(np.eye(3), np.array([-5.95, 0.0, 2.2]), K, 0.0)
pixels_uv, _ = cad.project_points_3d(fiducials_3d, true_pose)
recovered = cad.solve_pnp_dlt_gauss_newton(fiducials_3d, pixels_uv, K)
print(f"PnP reprojection RMSE = {recovered.reprojection_rmse_px:.3e} px")
```
