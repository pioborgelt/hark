"""Automatic HKWPv4 wake-phrase sync for ESPHome Hark Stage-1 satellites.

Discovers every ESPHome satellite exposing `esphome.*_set_hark_wake_word` via the
Home Assistant Core API (inside an add-on via `http://supervisor/core/api` and
`SUPERVISOR_TOKEN`, or standalone via `--ha-url` and `--ha-token`), checks whether
the satellite is already running the configured phrase, and pushes the compiled
~1.5 KB `HKWPv4` packet automatically over Wi-Fi.

Imports PyTorch lazily inside `compile_packet_base64()` so importing this module
in a long-running supervisor entrypoint (`hark_addon/run.py`) uses ~0 MB extra RAM.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

SERVICE_SUFFIX = "_set_hark_wake_word"
DEFAULT_SUPERVISOR_CORE_API = "http://supervisor/core/api"
DEFAULT_POLL_INTERVAL_SECONDS = 45.0


def primary_phrase_from_specs(
    phrases: str | Sequence[str],
    default_language: str = "en",
) -> tuple[str, int]:
    """Return `(primary_phrase_text, valid_phrase_count)` stripped of any `:lang` tag.

    Invalid or duplicate phrases are skipped exactly like the Wyoming server skips them, so one
    typo in the add-on configuration does not stop the satellites from being synced.
    """
    from .phrases import parse_phrase_spec, split_phrase_specs

    parsed: list[tuple[str, str]] = []
    for spec in split_phrase_specs(phrases):
        try:
            item = parse_phrase_spec(spec, default_language=default_language)
        except ValueError as exc:
            print(f"Skipping wake phrase {spec!r} for ESP32 sync: {exc}", file=sys.stderr)
            continue
        if item not in parsed:
            parsed.append(item)
    if not parsed:
        raise ValueError("At least one valid wake phrase is required")
    return parsed[0][0], len(parsed)


def compile_packet_base64(
    phrase: str,
    *,
    sensitivity: str | float = "balanced",
    stage1_ckpt: str | Path | None = None,
    v5_release_dir: str | Path | None = None,
    esp_profile: str = "h208",
    threshold: float | None = None,
) -> dict[str, Any]:
    """Compile a wake phrase into a base64-encoded HKWPv5 (zero-PyTorch!) or legacy HKWPv4 packet."""
    if not stage1_ckpt:
        from .v5_runtime import (
            OnnxEspV5Compiler,
            load_esp_v5_bin,
            resolve_v5_release_dir,
            resolve_v5_sensitivity,
        )

        v5_dir = resolve_v5_release_dir(
            v5_release_dir,
            cache_dir=os.environ.get("HARK_CACHE_DIR"),
            esp_profile=esp_profile,
            log=lambda msg: print(msg, file=sys.stderr),
        )
        if v5_dir is not None:
            prof = esp_profile
            bin_p = v5_dir / f"hark_esp_v5_{prof}_int8.bin"
            comp_p = v5_dir / f"hark_esp_v5_{prof}_compiler.onnx"
            bg_p = v5_dir / f"hark_esp_v5_{prof}_bg_bank.npz"
            if not bin_p.is_file():
                alt = "h144" if prof == "h208" else "h208"
                if (v5_dir / f"hark_esp_v5_{alt}_int8.bin").is_file():
                    prof = alt
                    bin_p = v5_dir / f"hark_esp_v5_{prof}_int8.bin"
                    comp_p = v5_dir / f"hark_esp_v5_{prof}_compiler.onnx"
                    bg_p = v5_dir / f"hark_esp_v5_{prof}_bg_bank.npz"
            esp_bin = load_esp_v5_bin(bin_p)
            compiler = OnnxEspV5Compiler(comp_p, esp_bin, bg_bank_npz=bg_p)
            raw, meta = compiler.compile(phrase)
            b64 = base64.b64encode(raw).decode("ascii")
            s1_thresh = float(threshold) if threshold is not None else float(resolve_v5_sensitivity(sensitivity)["s1_threshold"])
            return {
                "format": "HKWPv5",
                "esp_profile": prof,
                "phrase": phrase,
                "packet_base64": b64,
                "threshold": round(s1_thresh, 3),
                "raw_bytes": len(raw),
                "chars_L": int(meta["L"]),
                "cal_offset": round(float(meta["cal_offset"]), 4),
                "cal_scale": round(float(meta["cal_scale"]), 4),
            }

    from .esp_v4_model import compile_hkwp4_packet, load_esp_v4_checkpoint, unpack_hkwp4_packet
    from .streaming import resolve_checkpoint
    from .v4_runtime import resolve_v4_sensitivity

    ckpt_path = resolve_checkpoint("stage1", stage1_ckpt)
    esp, comp, _ = load_esp_v4_checkpoint(ckpt_path, device="cpu", simulate_int8=False)
    raw = compile_hkwp4_packet(esp, comp, phrase)
    meta = unpack_hkwp4_packet(raw)
    b64 = base64.b64encode(raw).decode("ascii")
    s1_thresh = float(threshold) if threshold is not None else float(resolve_v4_sensitivity(sensitivity)["s1_threshold"])
    return {
        "format": "HKWPv4",
        "phrase": phrase,
        "packet_base64": b64,
        "threshold": round(s1_thresh, 3),
        "raw_bytes": len(raw),
        "chars_L": int(meta["L"]),
    }


def discover_hark_services(services_payload: Any) -> list[str]:
    """Extract sorted `esphome` service names ending in `_set_hark_wake_word`."""
    if not isinstance(services_payload, list):
        return []
    found: list[str] = []
    for entry in services_payload:
        if not isinstance(entry, dict) or entry.get("domain") != "esphome":
            continue
        services = entry.get("services")
        if isinstance(services, dict):
            for name in services:
                if isinstance(name, str) and name.endswith(SERVICE_SUFFIX):
                    found.append(name)
    return sorted(set(found))


def extract_satellite_phrase_states(states_payload: Any) -> dict[str, str]:
    """Map `<device_slug>` -> current state of `sensor.<device_slug>_hark_stage_1_phrase`."""
    if not isinstance(states_payload, list):
        return {}
    suffix = "_hark_stage_1_phrase"
    result: dict[str, str] = {}
    for item in states_payload:
        if not isinstance(item, dict):
            continue
        entity_id = item.get("entity_id", "")
        if not isinstance(entity_id, str) or not entity_id.startswith("sensor.") or not entity_id.endswith(suffix):
            continue
        slug = entity_id[len("sensor.") : -len(suffix)]
        state = item.get("state")
        if slug and isinstance(state, str):
            result[slug] = state
    return result


def extract_satellite_thresholds(states_payload: Any) -> dict[str, float]:
    """Map `<device_slug>` -> numeric state of `number.<device_slug>_hark_stage_1_threshold`."""
    if not isinstance(states_payload, list):
        return {}
    suffix = "_hark_stage_1_threshold"
    result: dict[str, float] = {}
    for item in states_payload:
        entity_id = item.get("entity_id", "") if isinstance(item, dict) else ""
        if not isinstance(entity_id, str) or not entity_id.startswith("number.") or not entity_id.endswith(suffix):
            continue
        try:
            result[entity_id[len("number.") : -len(suffix)]] = float(item.get("state"))
        except (TypeError, ValueError):
            continue
    return result


@dataclass
class SyncResult:
    discovered: list[str] = field(default_factory=list)
    pushed: list[str] = field(default_factory=list)
    skipped_in_sync: list[str] = field(default_factory=list)
    skipped_unavailable: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


class EspHomePhraseSyncer:
    """Stdlib-only syncer that keeps ESPHome Hark Stage-1 satellites matched to the active phrase."""

    def __init__(
        self,
        *,
        phrase: str,
        packet_base64: str,
        threshold: float,
        api_url: str = DEFAULT_SUPERVISOR_CORE_API,
        token: str | None = None,
        timeout: float = 15.0,
        logger: Callable[[str], None] | None = None,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        self.phrase = phrase
        self.packet_base64 = packet_base64
        self.threshold = float(threshold)
        self.api_url = api_url.rstrip("/")
        self.token = token if token is not None else os.environ.get("SUPERVISOR_TOKEN", "")
        self.timeout = float(timeout)
        self._log = logger or (lambda msg: print(f"[hark-esp-sync] {msg}", flush=True))
        self._urlopen = urlopen
        # Tracks satellites we already synced (handles satellites with renamed phrase sensors
        # and avoids overwriting manual per-satellite threshold tweaks in Home Assistant).
        self._synced_services: set[str] = set()
        self._last_api_error: str | None = None

    def _request_json(self, path: str, *, method: str = "GET", payload: dict[str, Any] | None = None) -> Any:
        headers = {"Authorization": f"Bearer {self.token}"}
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{self.api_url}{path}", data=data, method=method, headers=headers)
        with self._urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read()
            if not raw:
                return None
            return json.loads(raw.decode("utf-8"))

    def sync_once(self) -> SyncResult:
        res = SyncResult()
        if not self.token:
            return res

        try:
            services_payload = self._request_json("/services")
            states_payload = self._request_json("/states")
        except (OSError, urllib.error.URLError, ValueError) as exc:
            err_str = str(exc)
            if err_str != self._last_api_error:
                self._log(f"Home Assistant API not ready for ESP32 Stage-1 sync ({exc}); will retry")
                self._last_api_error = err_str
            res.errors["api"] = err_str
            return res

        self._last_api_error = None
        services = discover_hark_services(services_payload)
        res.discovered = services
        if not services:
            return res

        phrase_states = extract_satellite_phrase_states(states_payload)
        thresholds = extract_satellite_thresholds(states_payload)
        payload = {
            "phrase": self.phrase,
            "packet_base64": self.packet_base64,
            "threshold": self.threshold,
        }

        for svc in services:
            slug = svc[: -len(SERVICE_SUFFIX)]
            current_phrase = phrase_states.get(slug)

            if current_phrase in ("unavailable", "unknown"):
                # Satellite offline or still booting; forget prior sync so it gets re-synced on reconnect.
                self._synced_services.discard(svc)
                res.skipped_unavailable.append(svc)
                continue

            if current_phrase is not None:
                # Same phrase: in sync, unless this add-on run has not pushed yet and the threshold
                # differs (new preset/sensitivity). Later manual tweaks on the device are kept.
                current_th = thresholds.get(slug)
                stale_th = (
                    svc not in self._synced_services
                    and current_th is not None
                    and abs(current_th - float(self.threshold)) > 0.011
                )
                if current_phrase == self.phrase and not stale_th:
                    self._synced_services.add(svc)
                    res.skipped_in_sync.append(svc)
                    continue
                # Phrase differs (fresh boot, firmware update, or user changed phrase in add-on): push!
            elif svc in self._synced_services:
                # Entity was renamed/disabled so we cannot inspect current_phrase; push once per run.
                res.skipped_in_sync.append(svc)
                continue

            try:
                self._request_json(f"/services/esphome/{svc}", method="POST", payload=payload)
                self._synced_services.add(svc)
                res.pushed.append(svc)
                self._log(
                    f"Synced ESP32 Stage-1 wake phrase {self.phrase!r} "
                    f"(threshold={self.threshold:.2f}) -> esphome.{svc}"
                )
            except (OSError, urllib.error.URLError, ValueError) as exc:
                res.errors[svc] = str(exc)
                self._log(f"Failed to push Stage-1 packet to esphome.{svc}: {exc}")

        return res

    def run_forever(
        self,
        stop_event: threading.Event,
        *,
        poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
        initial_delay: float = 3.0,
    ) -> None:
        if initial_delay > 0 and stop_event.wait(initial_delay):
            return
        while not stop_event.is_set():
            self.sync_once()
            if stop_event.wait(poll_interval):
                return


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compile and/or sync Hark v0.5 HKWPv5 (or legacy HKWPv4) packets to ESPHome satellites")
    p.add_argument("--phrase", action="append", default=[], help="Wake phrase spec (repeatable; first is synced)")
    p.add_argument("--sensitivity", default="balanced", help="Hark sensitivity preset or float")
    p.add_argument("--threshold", type=float, default=None, help="Explicit Stage-1 threshold override")
    p.add_argument("--v5-release", default="", help="Optional path to zero-PyTorch Hark v0.5 release directory")
    p.add_argument("--esp-profile", choices=["h208", "h144"], default="h208", help="ESP32-S3 profile (h208 or h144)")
    p.add_argument("--stage1-ckpt", default="", help="Optional legacy path to hark-v4-stage1-esp-int8.pt")
    p.add_argument("--compile-only", action="store_true", help="Print compiled JSON packet to stdout and exit")
    p.add_argument("--ha-url", default=DEFAULT_SUPERVISOR_CORE_API, help="Home Assistant Core API base URL")
    p.add_argument("--ha-token", default="", help="Home Assistant token (defaults to SUPERVISOR_TOKEN)")
    args = p.parse_args(argv)

    phrases = args.phrase or ["Okay Haus:de"]
    phrase_text, total = primary_phrase_from_specs(phrases)
    compiled = compile_packet_base64(
        phrase_text,
        sensitivity=args.sensitivity,
        stage1_ckpt=args.stage1_ckpt or None,
        v5_release_dir=args.v5_release or None,
        esp_profile=args.esp_profile,
        threshold=args.threshold,
    )
    compiled["total_phrases"] = total

    if args.compile_only:
        print(json.dumps(compiled))
        return 0

    token = args.ha_token or os.environ.get("SUPERVISOR_TOKEN", "")
    if not token:
        print("Error: set --ha-token or SUPERVISOR_TOKEN (or pass --compile-only)", file=sys.stderr)
        return 2

    api_url = args.ha_url.rstrip("/")
    if not api_url.endswith("/api"):
        api_url = f"{api_url}/api"

    syncer = EspHomePhraseSyncer(
        phrase=compiled["phrase"],
        packet_base64=compiled["packet_base64"],
        threshold=compiled["threshold"],
        api_url=api_url,
        token=token,
    )
    res = syncer.sync_once()
    print(json.dumps({
        "phrase": compiled["phrase"],
        "threshold": compiled["threshold"],
        "raw_bytes": compiled["raw_bytes"],
        "discovered": res.discovered,
        "pushed": res.pushed,
        "skipped_in_sync": res.skipped_in_sync,
        "skipped_unavailable": res.skipped_unavailable,
        "errors": res.errors,
    }, indent=2))
    return 1 if res.errors else 0


if __name__ == "__main__":
    sys.exit(main())
