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
6. **Measured / as-built 22-circuit coil substitution** (`hardware/coils.py`,
   `w7x-twin coilsdb`): `load_coilsdb_dump`, `measured_main_coils`, and offline
   error-field-calibrated as-built metrology (`results/hardware/coilsdb_substitution.json`).
7. **3D synthetic diagnostics, 89-channel Bayesian MAP tomography, blind OP2 prediction,
   and real-time EKF assimilation / closed-loop strike-line control**
   (`mhd/synthetic_diagnostics.py`, `records/archive.py`, `analyses/twin_ops.py`):
   `w7x-twin diagnostics` (`28 of 32` channels), `w7x-twin reconstruct` (89-channel Minerva
   `20171108.040` MAP tomography and Koeberl MaxEnt 2023), `w7x-twin campaign` (OP1.2a/b
   calibration, frozen parameters, blind withheld OP2.1/OP2.2 HHF `15 of 17` at `4.9 %`
   median error), and `w7x-twin assimilate` (`> 2 kHz` Joseph-form EKF observer and `64.5x`
   closed-loop strike-line excursion suppression).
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
