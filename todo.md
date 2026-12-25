# Operational boundaries and external inputs

Workbench and operational digital-twin subsystems stamped across `results/`:

1. **Box-ladder saturation scaling** (`plasma/transport.py`, `MixingLengthResponse`):
   separates primary calibration and pellet density-gradient branches, applies asymptotic
   continuum box-ladder scaling to `24 x 16` anchors on inner surfaces, and converts the
   `alpha0 = 0` bean-plane flux tube to the full-surface helical ribbon average.
2. **Two-temperature gas-fuelled vs post-pellet confinement** (`turbulence`, `profiles`):
   reproduces `0.70` to `0.72` times ISS04 in flat-core gas-fuelled operation (with ion
   temperature clamping near `1.3` to `1.5 keV`) and `1.04` to `1.40` times ISS04 on
   peaked post-pellet profiles without an ISS04 anchor, including the configuration-dependent
   pellet confinement boost in `standard` (`1.48x`) versus `high_mirror_ref167` (`0.93x`).
3. **Turbulence-dependent discharge and profile records** (`results/discharges/profile_residuals.json`,
   `results/plasma/computed.json`, `results/plasma/turbulent_transport.json`): regenerated
   with input dependency digests (`reads`).
4. **Configuration-library neoclassical drift-kinetic engine** (`plasma/neoclassical.py`,
   `w7x-twin neoclassical`): native Boozer coordinate transformation, Nemov bounce-averaged
   effective ripple, and downward block-Riccati Legendre-Fourier solver across `standard`,
   `high_mirror_ref167`, `narrow_mirror`, `op12a_22ka_mimic`, and `op2_22ka`.
5. **Three-dimensional multi-tube scrape-off-layer model** (`plasma/edge.py`,
   `w7x-twin sol3d`): coupled radial-poloidal-parallel SOL solver carrying neutral
   Knudsen/charge-exchange transport, Neuhauser carbon thermal-force transport, and
   non-coronal radiative detachment (`results/exhaust/sol_3d.json`).
6. **Measured / as-built 22-circuit coil substitution, 3D solid casing stress, contact
   hysteresis, and HHF cooling-loop thermo-hydraulics** (`hardware/coils.py`,
   `hardware/walls.py`, `w7x-twin coilsdb`): `load_coilsdb_dump`, `measured_main_coils`,
   offline error-field-calibrated as-built metrology, 3D Timoshenko space-frame coil-casing
   FEM, 8-node isoparametric `Hex8` B-bar continuum solid `316LN` casing and bolted-flange
   von Mises stress (`solve_coil_casing_solid_3d`, `57.0 MPa` body, `54.3 MPa` flange,
   `13.15×` `4.2 K` yield margin), Coulomb stick-slip inter-coil pad
   hysteresis (`114.1 µm` peak remanence), and `CuCrZr`/`CFC` swirl-tube subcooled boiling
   and Tong-75 CHF safety margins (`10.38×` at `4.1 MW/m²`, `4.18×` at `10 MW/m²`,
   `results/hardware/coilsdb_substitution.json`).
7. **11-system 3D synthetic diagnostics, 89-channel Bayesian and 26-DOF Gaussian-Process MAP
   tomography, blind OP2 prediction, sub-millimetre 22-circuit 3D-ROM, binary CODAC bus,
   C99-accelerated 37-state radial PDE observer, plant-interlock MPC, CAD-constrained
   photogrammetry, and playable FPS 3D twin** (`mhd/synthetic_diagnostics.py`,
   `mhd/control.py`, `mhd/_fast_control.c`, `hardware/cad.py`, `records/archive.py`,
   `analyses/twin_ops.py`, `artifact/w7x_twin3d.html`):
   `w7x-twin diagnostics` (`32 of 32` channels, `100 %`, across 11 installed 3D diagnostic
   systems without fuelling-class switches), `w7x-twin reconstruct` (89-channel Minerva
   `20171108.040` 5-parameter `χ²/dof = 0.136` and 26-DOF non-parametric Gaussian-Process
   `χ²/dof = 0.175` MAP tomography and Koeberl MaxEnt 2023), `w7x-twin campaign` (OP1.2a/b
   calibration `15 of 16`, frozen parameters, blind withheld OP2.1/OP2.2 HHF `17 of 17`,
   `100 %`, `8.4 %` median error), and `w7x-twin assimilate` (32-snapshot 22-circuit 3D POD +
   Matérn-5/2 `EquilibriumROM` at `0.860 mm` LOO 3D LCFS RMSE and `0.126 ms/solve` with
   `n = 1` trim and `n = 2` control response, `25.8 µs` seqlock `mmap` / `61.9 µs` UDP binary
   CODAC bus, `3.34 kHz` 4-state EKF plus C99-accelerated `1.46 kHz` live-geometry 37-state
   RAPTOR 1D radial transport-PDE observer across `131` spatial channels, two-rate
   `1.24 ms` `AsyncRealtimeTwinSupervisor` backed by unified CUDA `#561/#1119/#1120/#1121`
   hot-restarted free-boundary VMEC++ (`934.0 ms` GPU `NESTOR`, `1494.9 ms/eq` 6-slot
   `vmecpp.run_batch`), and `75.3×` PI / `39.3×` plant-interlock `ConstrainedStrikeMPC`
   strike-line stabilization).
8. **Current geometry and dependency provenance** (`w7x-twin records`, `w7x-twin validate`):
   every record under `results/` carries the current geometry digest and current `reads`
   hashes.
9. **Flow-shear quench command** (`w7x-twin shear-quench`): derives the radial Waltz
   `r(s) |iota(s)| / R_0` quench rule from imposed-shear `stella` runs and writes stamped
   `results/turbulence/shear_quench.json`.
10. **Bean-plane connection-length command** (`w7x-twin connection-length`): traces the
    vessel-wall connection-length field across `60` toroidal turns, renders
    `docs/w7x_connection_length_standard.png`, and writes
    `results/exhaust/connection_length.json`.

## Remaining external institute & HPC inputs

- **Live IPP intranet services**: `http://esb.ipp-hgw.mpg.de:8280/services/CoilsDBRest` and
  `http://archive-webapi.ipp-hgw.mpg.de/ArchiveDB/codac/W7X` resolve inside IPP Greifswald;
  setting `W7X_TWIN_COILSDB_URL` and `W7X_TWIN_ARCHIVEDB_URL` connects the verified live HTTP
  wire-protocol clients to an SSH tunnel or mirror, while offline runs consume exported JSON
  snapshots and the packaged multi-campaign archive seamlessly.
- **Multi-configuration nonlinear `stella` box ladders**: the nonlinear saturation response
  curve is measured on `standard`; extending 4-rung (`24 x 16` to `96 x 64`) nonlinear
  `stella` campaigns to `high_mirror_ref167`, `narrow_mirror`, `op12a_22ka_mimic`, and
  `op2_22ka` requires multi-day MPI runs with `W7X_TWIN_STELLA`.
