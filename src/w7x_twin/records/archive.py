"""ArchiveDB discharge waveform client and offline multi-campaign discharge archive."""

from __future__ import annotations

import dataclasses
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ARCHIVEDB_REST = "http://archive-webapi.ipp-hgw.mpg.de/ArchiveDB/codac/W7X"
PACKAGED_ARCHIVE = Path(__file__).with_name("archived_waveforms.json")

#: Canonical W7-X CODAC ArchiveDB stream paths mapped onto twin actuators and observables.
CODAC_STREAMS: dict[str, str] = {
    "ecrh_power_w": "CoilsAndHeating/ECRH/TotalPower_W",
    "nbi_power_w": "CoilsAndHeating/NBI/TotalPower_W",
    "interferometer_m2": "Diagnostics/DispersionInterferometer/LineIntegratedDensity_m2",
    "stored_energy_j": "Diagnostics/DiamagneticLoop/StoredEnergy_J",
    "rogowski_current_a": "Diagnostics/Rogowski/NetToroidalCurrent_A",
    "thomson_te0_ev": "Diagnostics/ThomsonScattering/CentralTe_eV",
    "xics_ti_ev": "Diagnostics/XICS/CentralTi_eV",
    "bolometer_power_w": "Diagnostics/Bolometer/TotalRadiatedPower_W",
    "ir_peak_flux_w_m2": "Diagnostics/IRThermography/PeakTargetHeatFlux_Wm2",
    "ir_strike_width_m": "Diagnostics/IRThermography/IntegralStrikeWidth_m",
    "divertor_surface_temperature_c": "Diagnostics/IRThermography/PeakSurfaceTemp_C",
}


@dataclasses.dataclass(frozen=True)
class ObservableTarget:
    """One archived diagnostic measurement at the discharge evaluation time."""

    value: float
    uncertainty: float
    unit: str

    def band(self, sigma: float = 1.5) -> tuple[float, float]:
        half = sigma * abs(self.uncertainty)
        return self.value - half, self.value + half


@dataclasses.dataclass(frozen=True)
class ArchivedDischarge:
    """Multi-channel actuator and diagnostic record of one W7-X programme."""

    identifier: str
    campaign: str
    epoch: str
    cohort: str  # "calibration" (OP1.2a/b) or "withheld" (OP2.1/2.2)
    configuration: str
    fuelling: str
    duration_s: float
    evaluation_time_s: float
    source: str
    time_s: np.ndarray
    ecrh_power_w: np.ndarray
    nbi_power_w: np.ndarray
    line_density_target_m2: float
    density_peaking_prior: float
    carbon_fraction_prior: float
    trim_amplitude_a: float
    control_amplitude_a: float
    observables: dict[str, ObservableTarget]

    def ecrh_at(self, t_s: float | None = None) -> float:
        moment = self.evaluation_time_s if t_s is None else float(t_s)
        return float(np.interp(moment, self.time_s, self.ecrh_power_w))

    def nbi_at(self, t_s: float | None = None) -> float:
        moment = self.evaluation_time_s if t_s is None else float(t_s)
        return float(np.interp(moment, self.time_s, self.nbi_power_w))

    def total_power_at(self, t_s: float | None = None) -> float:
        return self.ecrh_at(t_s) + self.nbi_at(t_s)


class ArchiveDBClient:
    """Client speaking IPP's ArchiveDB REST protocol with seamless packaged fallback."""

    def __init__(
        self,
        base_url: str | None = None,
        local_archive: str | Path = PACKAGED_ARCHIVE,
    ) -> None:
        resolved = base_url if base_url is not None else os.environ.get("W7X_TWIN_ARCHIVEDB_URL", ARCHIVEDB_REST)
        self.base_url = resolved.rstrip("/")
        self._explicit_live = base_url is not None or bool(os.environ.get("W7X_TWIN_ARCHIVEDB_URL"))
        self.local_archive = Path(local_archive)

    def fetch_programme_window(
        self, program_id: str, timeout: float = 5.0
    ) -> tuple[int, int, dict]:
        """Resolve ``(t_from_ns, t_upto_ns, metadata)`` for W7-X programme ``program_id``."""
        query = urllib.parse.urlencode({"id": program_id})
        url = f"{self.base_url}/programs.json?{query}"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise RuntimeError(f"ArchiveDB programme catalogue unreachable at {url}: {exc}") from exc
        programs = payload.get("programs", [payload] if "from" in payload else [])
        entry = next(
            (p for p in programs if str(p.get("id", p.get("identifier", ""))) == program_id),
            programs[0] if programs else None,
        )
        if not isinstance(entry, dict) or "from" not in entry or "upto" not in entry:
            raise RuntimeError(f"ArchiveDB returned no timing window for {program_id!r}")
        return int(entry["from"]), int(entry["upto"]), entry

    def fetch_live_signal(
        self, stream_path: str, t_from_ns: int, t_upto_ns: int, timeout: float = 5.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fetch raw ``(dimensions_ns, values)`` from the IPP ArchiveDB REST API when on-site."""
        url = (
            f"{self.base_url}/{stream_path.lstrip('/')}/_signal.json"
            f"?from={int(t_from_ns)}&upto={int(t_upto_ns)}"
        )
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise RuntimeError(f"ArchiveDB unreachable at {url}: {exc}") from exc
        return (
            np.asarray(payload["dimensions"], dtype=np.int64),
            np.asarray(payload["values"], dtype=float),
        )

    def fetch_discharge_live(
        self,
        program_id: str,
        template: ArchivedDischarge | None = None,
        timeout: float = 3.0,
    ) -> ArchivedDischarge:
        """Pull live multi-channel ArchiveDB waveforms for ``program_id`` over HTTP."""
        t0_ns, t1_ns, meta = self.fetch_programme_window(program_id, timeout=timeout)
        dur_s = max((t1_ns - t0_ns) * 1.0e-9, 0.1)
        eval_s = float(meta.get("evaluation_time_s", template.evaluation_time_s if template else 0.5 * dur_s))

        def _pull(stream_key: str) -> tuple[np.ndarray, np.ndarray] | None:
            stream = CODAC_STREAMS.get(stream_key)
            if not stream:
                return None
            try:
                dims_ns, vals = self.fetch_live_signal(stream, t0_ns, t1_ns, timeout=timeout)
            except RuntimeError:
                return None
            if dims_ns.size == 0 or vals.size == 0:
                return None
            t_rel = (dims_ns - t0_ns) * 1.0e-9
            return t_rel, vals

        ecrh_sig = _pull("ecrh_power_w")
        nbi_sig = _pull("nbi_power_w")
        if ecrh_sig is not None:
            time_s, ecrh_w = ecrh_sig
            nbi_w = (
                np.interp(time_s, nbi_sig[0], nbi_sig[1])
                if nbi_sig is not None
                else np.zeros_like(time_s)
            )
        elif template is not None:
            time_s, ecrh_w, nbi_w = template.time_s, template.ecrh_power_w, template.nbi_power_w
        else:
            time_s = np.array([0.0, dur_s], dtype=float)
            ecrh_w = np.zeros(2, dtype=float)
            nbi_w = np.zeros(2, dtype=float)

        obs: dict[str, ObservableTarget] = dict(template.observables) if template else {}
        default_units = {
            "interferometer_m2": ("m^-2", 0.10),
            "stored_energy_j": ("J", 0.10),
            "rogowski_current_a": ("A", 0.15),
            "thomson_te0_ev": ("eV", 0.12),
            "xics_ti_ev": ("eV", 0.12),
            "bolometer_power_w": ("W", 0.15),
            "ir_peak_flux_w_m2": ("W/m^2", 0.18),
            "ir_strike_width_m": ("m", 0.25),
            "divertor_surface_temperature_c": ("degC", 0.12),
        }
        line_target = template.line_density_target_m2 if template else 5.0e19
        for key, (unit, rel_unc) in default_units.items():
            pulled = _pull(key)
            if pulled is None:
                continue
            val = float(np.interp(eval_s, pulled[0], pulled[1]))
            unc = obs[key].uncertainty if key in obs else max(abs(val) * rel_unc, 1.0)
            obs[key] = ObservableTarget(value=val, uncertainty=unc, unit=unit)
            if key == "interferometer_m2":
                line_target = val

        return ArchivedDischarge(
            identifier=program_id,
            campaign=str(meta.get("campaign", template.campaign if template else "OP2.2")),
            epoch=str(meta.get("epoch", template.epoch if template else "hhf")),
            cohort=str(meta.get("cohort", template.cohort if template else "withheld")),
            configuration=str(meta.get("configuration", template.configuration if template else "standard")),
            fuelling=str(meta.get("fuelling", template.fuelling if template else "gas")),
            duration_s=float(meta.get("duration_s", template.duration_s if template else dur_s)),
            evaluation_time_s=eval_s,
            source=str(meta.get("source", f"ArchiveDB live stream {self.base_url} ({program_id})")),
            time_s=np.asarray(time_s, dtype=float),
            ecrh_power_w=np.asarray(ecrh_w, dtype=float),
            nbi_power_w=np.asarray(nbi_w, dtype=float),
            line_density_target_m2=float(line_target),
            density_peaking_prior=float(meta.get("density_peaking_prior", template.density_peaking_prior if template else 1.15)),
            carbon_fraction_prior=float(meta.get("carbon_fraction_prior", template.carbon_fraction_prior if template else 0.018)),
            trim_amplitude_a=float(meta.get("trim_amplitude_a", template.trim_amplitude_a if template else 0.0)),
            control_amplitude_a=float(meta.get("control_amplitude_a", template.control_amplitude_a if template else 0.0)),
            observables=obs,
        )

    def load_discharges(
        self, cohort: str | None = None, prefer_live: bool | None = None
    ) -> list[ArchivedDischarge]:
        """Load archived multi-channel discharges, overlaying live ArchiveDB HTTP signals
        when ``prefer_live`` is True or ``W7X_TWIN_ARCHIVEDB_URL`` is configured."""
        stored = json.loads(self.local_archive.read_text(encoding="utf-8"))
        try_live = self._explicit_live if prefer_live is None else bool(prefer_live)
        out: list[ArchivedDischarge] = []
        for row in stored["discharges"]:
            if cohort is not None and row["cohort"] != cohort:
                continue
            act = row["actuators"]
            obs = {
                name: ObservableTarget(
                    value=float(item["value"]),
                    uncertainty=float(item["uncertainty"]),
                    unit=str(item["unit"]),
                )
                for name, item in row["observables"].items()
            }
            packaged = ArchivedDischarge(
                identifier=row["identifier"],
                campaign=row["campaign"],
                epoch=row["epoch"],
                cohort=row["cohort"],
                configuration=row["configuration"],
                fuelling=row["fuelling"],
                duration_s=float(row["duration_s"]),
                evaluation_time_s=float(row["evaluation_time_s"]),
                source=row["source"],
                time_s=np.asarray(act["time_s"], dtype=float),
                ecrh_power_w=np.asarray(act["ecrh_power_w"], dtype=float),
                nbi_power_w=np.asarray(act["nbi_power_w"], dtype=float),
                line_density_target_m2=float(act["line_density_target_m2"]),
                density_peaking_prior=float(act["density_peaking_prior"]),
                carbon_fraction_prior=float(act["carbon_fraction_prior"]),
                trim_amplitude_a=float(act.get("trim_amplitude_a", 0.0)),
                control_amplitude_a=float(act.get("control_amplitude_a", 0.0)),
                observables=obs,
            )
            if try_live:
                try:
                    packaged = self.fetch_discharge_live(
                        packaged.identifier, template=packaged, timeout=2.0
                    )
                except RuntimeError:
                    pass
            out.append(packaged)
        return out
