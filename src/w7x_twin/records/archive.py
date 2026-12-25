"""ArchiveDB discharge waveform client, multi-slice offline campaign archive, and
deterministic binary CODAC fast-control network bus (IEEE-754 UDP and seqlock ``mmap``)."""

from __future__ import annotations

import dataclasses
import json
import mmap
import os
import socket
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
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

    def synthesize_time_traces(self, samples: int = 121) -> dict[str, np.ndarray]:
        """Reconstruct full-shot multi-channel diagnostic time series anchored to the
        discharge's heating waveform and measured evaluation-time observables."""
        t_grid = np.linspace(0.0, self.duration_s, max(int(samples), 5))
        p_ec = np.interp(t_grid, self.time_s, self.ecrh_power_w)
        p_nb = np.interp(t_grid, self.time_s, self.nbi_power_w)
        p_eff = np.maximum(p_ec + 0.58 * p_nb, 0.0)
        p_eval = max(self.ecrh_at() + 0.58 * self.nbi_at(), 1.0e5)

        w_eval = self.observables["stored_energy_j"].value if "stored_energy_j" in self.observables else 0.5e6
        n_eval = self.observables["interferometer_m2"].value if "interferometer_m2" in self.observables else self.line_density_target_m2
        i_eval = self.observables["rogowski_current_a"].value if "rogowski_current_a" in self.observables else 0.0

        dt = float(t_grid[1] - t_grid[0])
        tau_e = 0.16
        tau_lr = 5.5
        w_raw = np.zeros_like(t_grid)
        i_raw = np.zeros_like(t_grid)
        for k in range(1, len(t_grid)):
            p_r = p_eff[k] / p_eval
            w_t = w_eval * (p_r**0.42) if p_r > 1.0e-3 else 0.0
            w_raw[k] = w_raw[k - 1] + (dt / max(tau_e, dt)) * (w_t - w_raw[k - 1])
            i_t = i_eval * (p_r**0.65) if p_r > 1.0e-3 else 0.0
            i_raw[k] = i_raw[k - 1] + (dt / max(tau_lr, dt)) * (i_t - i_raw[k - 1])

        w_at_ev = float(np.interp(self.evaluation_time_s, t_grid, w_raw))
        if abs(w_at_ev) > 1.0e3:
            w_raw *= w_eval / w_at_ev
        i_at_ev = float(np.interp(self.evaluation_time_s, t_grid, i_raw))
        if abs(i_eval) > 10.0 and abs(i_at_ev) > 10.0:
            i_raw *= i_eval / i_at_ev

        ramp = np.clip(t_grid / min(0.6, 0.25 * self.duration_s), 0.0, 1.0)
        ne_trace = n_eval * (0.15 + 0.85 * ramp) * np.where(p_eff > 1.0e4, 1.0, 0.25)
        return {
            "time_s": t_grid,
            "ecrh_power_w": p_ec,
            "nbi_power_w": p_nb,
            "stored_energy_j": w_raw,
            "interferometer_m2": ne_trace,
            "rogowski_current_a": i_raw,
        }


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


# -- Deterministic binary CODAC fast-control network bus (UDP & seqlock mmap) ------

CODAC_MAGIC = 0x57375842  # "W7XB"
CODAC_PROTOCOL_VERSION = 1
MSG_SENSOR_FRAME = 1
MSG_ACTUATOR_FRAME = 2

ECE_BUS_CHANNELS = 32
PROFILE_BUS_SHELLS = 12

_HEADER_STRUCT = struct.Struct("<IHHQII")
_SENSOR_BODY_STRUCT = struct.Struct("<8d32d12d12dI")
SENSOR_FRAME_BYTES = _HEADER_STRUCT.size + _SENSOR_BODY_STRUCT.size  # 540 bytes

_ACTUATOR_BODY_STRUCT = struct.Struct("<4d2d5d10d2dI")
ACTUATOR_FRAME_BYTES = _HEADER_STRUCT.size + _ACTUATOR_BODY_STRUCT.size  # 212 bytes

INTERLOCK_OK = 0
INTERLOCK_X2_CUTOFF = 1 << 0
INTERLOCK_SNIFFER_STRAY_RAD = 1 << 1
INTERLOCK_COIL_SLEW_LIMIT = 1 << 2
INTERLOCK_COIL_VOLTAGE_LIMIT = 1 << 3
INTERLOCK_QUENCH_MARGIN = 1 << 4
INTERLOCK_DIVERTOR_CHF = 1 << 5


@dataclasses.dataclass(frozen=True)
class CODACSensorFrame:
    """Single-MTU (540-byte) real-time CODAC fast-diagnostic datagram."""

    timestamp_ns: int
    sequence: int
    status_flags: int
    diamagnetic_flux_mwb: float
    rogowski_current_a: float
    saddle_flux_mwb: float
    interferometer_m2: float
    bolometer_power_w: float
    ir_peak_flux_w_m2: float
    strike_position_m: float
    subdivertor_pressure_pa: float
    ece_te_ev: tuple[float, ...]
    xics_ti_ev: tuple[float, ...]
    thomson_ne_m3: tuple[float, ...]

    def pack(self) -> bytes:
        if len(self.ece_te_ev) != ECE_BUS_CHANNELS:
            raise ValueError(f"expected {ECE_BUS_CHANNELS} ECE channels, got {len(self.ece_te_ev)}")
        if len(self.xics_ti_ev) != PROFILE_BUS_SHELLS or len(self.thomson_ne_m3) != PROFILE_BUS_SHELLS:
            raise ValueError(f"expected {PROFILE_BUS_SHELLS} profile shells")
        hdr = _HEADER_STRUCT.pack(
            CODAC_MAGIC,
            CODAC_PROTOCOL_VERSION,
            MSG_SENSOR_FRAME,
            int(self.timestamp_ns),
            int(self.sequence) & 0xFFFFFFFF,
            int(self.status_flags) & 0xFFFFFFFF,
        )
        payload_no_crc = struct.pack(
            "<8d32d12d12d",
            float(self.diamagnetic_flux_mwb),
            float(self.rogowski_current_a),
            float(self.saddle_flux_mwb),
            float(self.interferometer_m2),
            float(self.bolometer_power_w),
            float(self.ir_peak_flux_w_m2),
            float(self.strike_position_m),
            float(self.subdivertor_pressure_pa),
            *(float(v) for v in self.ece_te_ev),
            *(float(v) for v in self.xics_ti_ev),
            *(float(v) for v in self.thomson_ne_m3),
        )
        crc = zlib.crc32(hdr + payload_no_crc) & 0xFFFFFFFF
        return hdr + payload_no_crc + struct.pack("<I", crc)

    @classmethod
    def unpack(cls, raw: bytes | memoryview) -> "CODACSensorFrame":
        buf = bytes(raw)
        if len(buf) != SENSOR_FRAME_BYTES:
            raise ValueError(f"expected {SENSOR_FRAME_BYTES}-byte sensor frame, got {len(buf)}")
        magic, ver, mtype, ts_ns, seq, flags = _HEADER_STRUCT.unpack_from(buf, 0)
        if magic != CODAC_MAGIC or ver != CODAC_PROTOCOL_VERSION or mtype != MSG_SENSOR_FRAME:
            raise ValueError("invalid CODAC sensor frame header")
        expected_crc = zlib.crc32(buf[:-4]) & 0xFFFFFFFF
        vals = _SENSOR_BODY_STRUCT.unpack_from(buf, _HEADER_STRUCT.size)
        if vals[-1] != expected_crc:
            raise ValueError(f"CODAC sensor frame CRC32 mismatch ({vals[-1]:#x} != {expected_crc:#x})")
        return cls(
            timestamp_ns=int(ts_ns),
            sequence=int(seq),
            status_flags=int(flags),
            diamagnetic_flux_mwb=float(vals[0]),
            rogowski_current_a=float(vals[1]),
            saddle_flux_mwb=float(vals[2]),
            interferometer_m2=float(vals[3]),
            bolometer_power_w=float(vals[4]),
            ir_peak_flux_w_m2=float(vals[5]),
            strike_position_m=float(vals[6]),
            subdivertor_pressure_pa=float(vals[7]),
            ece_te_ev=tuple(float(x) for x in vals[8:40]),
            xics_ti_ev=tuple(float(x) for x in vals[40:52]),
            thomson_ne_m3=tuple(float(x) for x in vals[52:64]),
        )


@dataclasses.dataclass(frozen=True)
class CODACActuatorFrame:
    """Single-MTU (212-byte) real-time CODAC plasma-control actuator command datagram."""

    timestamp_ns: int
    sequence: int
    interlock_mask: int
    ecrh_power_w: float
    nbi_power_w: float
    eccd_current_cmd_a: float
    gas_puff_rate_pa_m3_s: float
    planar_trim_cmd_a: tuple[float, float]
    trim_coil_cmd_a: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    control_coil_cmd_a: tuple[float, ...] = (0.0,) * 10
    coil_voltage_bus_v: tuple[float, float] = (0.0, 0.0)

    def pack(self) -> bytes:
        if len(self.planar_trim_cmd_a) != 2 or len(self.trim_coil_cmd_a) != 5 or len(self.control_coil_cmd_a) != 10:
            raise ValueError("invalid coil command tuple dimensions")
        hdr = _HEADER_STRUCT.pack(
            CODAC_MAGIC,
            CODAC_PROTOCOL_VERSION,
            MSG_ACTUATOR_FRAME,
            int(self.timestamp_ns),
            int(self.sequence) & 0xFFFFFFFF,
            int(self.interlock_mask) & 0xFFFFFFFF,
        )
        payload_no_crc = struct.pack(
            "<4d2d5d10d2d",
            float(self.ecrh_power_w),
            float(self.nbi_power_w),
            float(self.eccd_current_cmd_a),
            float(self.gas_puff_rate_pa_m3_s),
            *(float(v) for v in self.planar_trim_cmd_a),
            *(float(v) for v in self.trim_coil_cmd_a),
            *(float(v) for v in self.control_coil_cmd_a),
            *(float(v) for v in self.coil_voltage_bus_v),
        )
        crc = zlib.crc32(hdr + payload_no_crc) & 0xFFFFFFFF
        return hdr + payload_no_crc + struct.pack("<I", crc)

    @classmethod
    def unpack(cls, raw: bytes | memoryview) -> "CODACActuatorFrame":
        buf = bytes(raw)
        if len(buf) != ACTUATOR_FRAME_BYTES:
            raise ValueError(f"expected {ACTUATOR_FRAME_BYTES}-byte actuator frame, got {len(buf)}")
        magic, ver, mtype, ts_ns, seq, ilock = _HEADER_STRUCT.unpack_from(buf, 0)
        if magic != CODAC_MAGIC or ver != CODAC_PROTOCOL_VERSION or mtype != MSG_ACTUATOR_FRAME:
            raise ValueError("invalid CODAC actuator frame header")
        expected_crc = zlib.crc32(buf[:-4]) & 0xFFFFFFFF
        vals = _ACTUATOR_BODY_STRUCT.unpack_from(buf, _HEADER_STRUCT.size)
        if vals[-1] != expected_crc:
            raise ValueError(f"CODAC actuator frame CRC32 mismatch ({vals[-1]:#x} != {expected_crc:#x})")
        return cls(
            timestamp_ns=int(ts_ns),
            sequence=int(seq),
            interlock_mask=int(ilock),
            ecrh_power_w=float(vals[0]),
            nbi_power_w=float(vals[1]),
            eccd_current_cmd_a=float(vals[2]),
            gas_puff_rate_pa_m3_s=float(vals[3]),
            planar_trim_cmd_a=(float(vals[4]), float(vals[5])),
            trim_coil_cmd_a=tuple(float(x) for x in vals[6:11]),
            control_coil_cmd_a=tuple(float(x) for x in vals[11:21]),
            coil_voltage_bus_v=(float(vals[21]), float(vals[22])),
        )


_RING_HDR = struct.Struct("<IIIIQQ32x")


class CODACSharedMemoryRing:
    """Seqlock-protected ``mmap`` shared-memory ring buffer for deterministic sub-50-us IPC."""

    def __init__(
        self,
        frame_bytes: int = SENSOR_FRAME_BYTES,
        capacity: int = 256,
        backing_path: str | Path | None = None,
        create: bool = True,
    ) -> None:
        if capacity < 2 or (capacity & (capacity - 1)) != 0:
            raise ValueError("ring capacity must be a power of two >= 2")
        self.frame_bytes = int(frame_bytes)
        self.capacity = int(capacity)
        padded_payload = ((self.frame_bytes + 7) // 8) * 8
        self._padded_payload = padded_payload
        self.slot_bytes = 16 + padded_payload
        self.total_bytes = _RING_HDR.size + self.capacity * self.slot_bytes
        self._fh = None

        if backing_path is None:
            self._mm = mmap.mmap(-1, self.total_bytes)
            create = True
        else:
            p = Path(backing_path)
            if create or not p.is_file() or p.stat().st_size != self.total_bytes:
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "wb") as init_f:
                    init_f.write(b"\x00" * self.total_bytes)
                create = True
            self._fh = open(p, "r+b")  # noqa: SIM115
            self._mm = mmap.mmap(self._fh.fileno(), self.total_bytes)

        if create:
            _RING_HDR.pack_into(
                self._mm, 0, CODAC_MAGIC, CODAC_PROTOCOL_VERSION, self.capacity, self.frame_bytes, 0, 0
            )
        else:
            magic, ver, cap, fbytes, _, _ = _RING_HDR.unpack_from(self._mm, 0)
            if magic != CODAC_MAGIC or ver != CODAC_PROTOCOL_VERSION or cap != self.capacity or fbytes != self.frame_bytes:
                raise ValueError("shared-memory ring header mismatch")

    @property
    def write_count(self) -> int:
        return int(_RING_HDR.unpack_from(self._mm, 0)[4])

    def publish_raw(self, raw: bytes) -> int:
        if len(raw) != self.frame_bytes:
            raise ValueError(f"expected {self.frame_bytes} bytes, got {len(raw)}")
        _, _, _, _, w_idx, drops = _RING_HDR.unpack_from(self._mm, 0)
        slot = int(w_idx & (self.capacity - 1))
        base = _RING_HDR.size + slot * self.slot_bytes
        gen_odd = (w_idx << 1) | 1
        gen_even = (w_idx + 1) << 1
        struct.pack_into("<Q", self._mm, base, gen_odd)
        self._mm[base + 8 : base + 8 + self.frame_bytes] = raw
        struct.pack_into("<Q", self._mm, base + 8 + self._padded_payload, gen_even)
        _RING_HDR.pack_into(
            self._mm, 0, CODAC_MAGIC, CODAC_PROTOCOL_VERSION, self.capacity, self.frame_bytes, w_idx + 1, drops
        )
        return int(w_idx)

    def read_latest_raw(self, max_spins: int = 8) -> bytes | None:
        w_idx = self.write_count
        if w_idx == 0:
            return None
        target = w_idx - 1
        slot = int(target & (self.capacity - 1))
        base = _RING_HDR.size + slot * self.slot_bytes
        expected_even = (target + 1) << 1
        for _ in range(max_spins):
            g_tail = struct.unpack_from("<Q", self._mm, base + 8 + self._padded_payload)[0]
            payload = self._mm[base + 8 : base + 8 + self.frame_bytes]
            g_head = struct.unpack_from("<Q", self._mm, base)[0]
            if g_tail == expected_even and (g_head + 1) == g_tail:
                return payload
        return None

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None


class CODACUDPTransceiver:
    """Low-latency binary UDP datagram endpoint for CODAC sensor/actuator exchange."""

    def __init__(self, bind_host: str = "127.0.0.1", bind_port: int = 0, timeout_s: float = 0.05) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262144)
        self.sock.bind((bind_host, int(bind_port)))
        self.sock.settimeout(timeout_s)
        self.packets_sent = 0
        self.packets_received = 0
        self.sequence_gaps = 0
        self._last_rx_seq: int | None = None

    @property
    def address(self) -> tuple[str, int]:
        host, port = self.sock.getsockname()
        return str(host), int(port)

    def send_sensor(self, frame: CODACSensorFrame, dest: tuple[str, int]) -> None:
        self.sock.sendto(frame.pack(), dest)
        self.packets_sent += 1

    def send_actuator(self, frame: CODACActuatorFrame, dest: tuple[str, int]) -> None:
        self.sock.sendto(frame.pack(), dest)
        self.packets_sent += 1

    def recv_sensor(self) -> CODACSensorFrame:
        raw, _ = self.sock.recvfrom(2048)
        frame = CODACSensorFrame.unpack(raw)
        if self._last_rx_seq is not None and frame.sequence != (self._last_rx_seq + 1):
            self.sequence_gaps += 1
        self._last_rx_seq = frame.sequence
        self.packets_received += 1
        return frame

    def recv_actuator(self) -> CODACActuatorFrame:
        raw, _ = self.sock.recvfrom(2048)
        frame = CODACActuatorFrame.unpack(raw)
        self.packets_received += 1
        return frame

    def close(self) -> None:
        self.sock.close()


def benchmark_codac_ipc(iterations: int = 250) -> dict[str, float | int]:
    """Measure binary ``mmap`` ring-buffer and UDP datagram sensor->controller->plant RTT."""
    ring = CODACSharedMemoryRing(frame_bytes=SENSOR_FRAME_BYTES, capacity=256)
    plant_ep = CODACUDPTransceiver()
    ctrl_ep = CODACUDPTransceiver()
    sample_sensor = CODACSensorFrame(
        timestamp_ns=time.time_ns(),
        sequence=0,
        status_flags=0,
        diamagnetic_flux_mwb=-10.2,
        rogowski_current_a=-6800.0,
        saddle_flux_mwb=0.45,
        interferometer_m2=8.1e19,
        bolometer_power_w=1.8e6,
        ir_peak_flux_w_m2=3.9e6,
        strike_position_m=0.799,
        subdivertor_pressure_pa=4.6,
        ece_te_ev=tuple(np.linspace(3200.0, 120.0, ECE_BUS_CHANNELS).tolist()),
        xics_ti_ev=tuple(np.linspace(2400.0, 110.0, PROFILE_BUS_SHELLS).tolist()),
        thomson_ne_m3=tuple(np.linspace(8.5e19, 1.5e19, PROFILE_BUS_SHELLS).tolist()),
    )
    sample_act = CODACActuatorFrame(
        timestamp_ns=sample_sensor.timestamp_ns,
        sequence=0,
        interlock_mask=INTERLOCK_OK,
        ecrh_power_w=5.0e6,
        nbi_power_w=0.0,
        eccd_current_cmd_a=7200.0,
        gas_puff_rate_pa_m3_s=0.18,
        planar_trim_cmd_a=(-840.0, -840.0),
    )

    mmap_us = []
    udp_rtt_us = []
    try:
        for k in range(int(iterations)):
            sf = dataclasses.replace(sample_sensor, sequence=k, timestamp_ns=time.time_ns())
            t0 = time.perf_counter()
            ring.publish_raw(sf.pack())
            raw_back = ring.read_latest_raw()
            assert raw_back is not None
            _ = CODACSensorFrame.unpack(raw_back)
            mmap_us.append(1.0e6 * (time.perf_counter() - t0))

            t1 = time.perf_counter()
            plant_ep.send_sensor(sf, ctrl_ep.address)
            rx_s = ctrl_ep.recv_sensor()
            af = dataclasses.replace(sample_act, sequence=rx_s.sequence, timestamp_ns=rx_s.timestamp_ns)
            ctrl_ep.send_actuator(af, plant_ep.address)
            _ = plant_ep.recv_actuator()
            udp_rtt_us.append(1.0e6 * (time.perf_counter() - t1))
    finally:
        ring.close()
        plant_ep.close()
        ctrl_ep.close()

    return {
        "iterations": int(iterations),
        "sensor_frame_bytes": SENSOR_FRAME_BYTES,
        "actuator_frame_bytes": ACTUATOR_FRAME_BYTES,
        "mmap_median_us": float(np.median(mmap_us)),
        "mmap_p99_us": float(np.percentile(mmap_us, 99)),
        "udp_roundtrip_median_us": float(np.median(udp_rtt_us)),
        "udp_roundtrip_p99_us": float(np.percentile(udp_rtt_us, 99)),
        "sequence_gaps": int(ctrl_ep.sequence_gaps),
    }
