"""Unit tests for automatic ESPHome HKWPv4 phrase sync (hark.esp_sync)."""
from __future__ import annotations

import io
import json
import urllib.error

import pytest

from hark.esp_sync import (
    EspHomePhraseSyncer,
    discover_hark_services,
    extract_satellite_phrase_states,
    primary_phrase_from_specs,
)


class _FakeResponse:
    def __init__(self, payload, status: int = 200):
        self._raw = json.dumps(payload).encode("utf-8") if payload is not None else b""
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_primary_phrase_strips_language_tags():
    phrase, count = primary_phrase_from_specs(["Okay Haus:de", "Hey Jarvis:en"])
    assert phrase == "Okay Haus"
    assert count == 2

    phrase2, count2 = primary_phrase_from_specs(["fr:Bonjour Maison"])
    assert phrase2 == "Bonjour Maison"
    assert count2 == 1


def test_discover_hark_services_and_states():
    services = [
        {"domain": "light", "services": {"turn_on": {}}},
        {
            "domain": "esphome",
            "services": {
                "hark_respeaker_ab12cd_set_hark_wake_word": {},
                "home_assistant_voice_001122_set_hark_wake_word": {},
                "other_device_reboot": {},
            },
        },
    ]
    assert discover_hark_services(services) == [
        "hark_respeaker_ab12cd_set_hark_wake_word",
        "home_assistant_voice_001122_set_hark_wake_word",
    ]

    states = [
        {"entity_id": "sensor.hark_respeaker_ab12cd_hark_stage_1_phrase", "state": "Okay Haus"},
        {"entity_id": "sensor.home_assistant_voice_001122_hark_stage_1_phrase", "state": "unavailable"},
        {"entity_id": "number.hark_respeaker_ab12cd_hark_stage_1_threshold", "state": "0.34"},
    ]
    assert extract_satellite_phrase_states(states) == {
        "hark_respeaker_ab12cd": "Okay Haus",
        "home_assistant_voice_001122": "unavailable",
    }


def test_syncer_pushes_on_mismatch_skips_in_sync_and_resyncs_after_reboot():
    calls: list[tuple[str, str, dict | None]] = []
    phrase_state = {"hark_respeaker_ab12cd": "Okay Haus", "voice_pe_1": "unavailable"}

    def fake_urlopen(req, timeout=15.0):
        path = req.full_url.replace("http://supervisor/core/api", "")
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        calls.append((req.get_method(), path, body))
        if path == "/services":
            return _FakeResponse([
                {
                    "domain": "esphome",
                    "services": {
                        "hark_respeaker_ab12cd_set_hark_wake_word": {},
                        "voice_pe_1_set_hark_wake_word": {},
                        "renamed_sat_set_hark_wake_word": {},
                    },
                }
            ])
        if path == "/states":
            return _FakeResponse([
                {"entity_id": f"sensor.{slug}_hark_stage_1_phrase", "state": st}
                for slug, st in phrase_state.items()
            ])
        if path.startswith("/services/esphome/"):
            return _FakeResponse([])
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    logs: list[str] = []
    syncer = EspHomePhraseSyncer(
        phrase="Computer",
        packet_base64="SEtXUDQ=",
        threshold=0.34,
        token="test-token",
        logger=logs.append,
        urlopen=fake_urlopen,
    )

    # First pass: respeaker mismatches ("Okay Haus" != "Computer"), renamed_sat has no sensor -> push both.
    # voice_pe_1 is unavailable -> skip.
    r1 = syncer.sync_once()
    assert r1.pushed == ["hark_respeaker_ab12cd_set_hark_wake_word", "renamed_sat_set_hark_wake_word"]
    assert r1.skipped_unavailable == ["voice_pe_1_set_hark_wake_word"]
    assert not r1.errors

    pushed_posts = [c for c in calls if c[0] == "POST"]
    assert len(pushed_posts) == 2
    assert pushed_posts[0][2] == {
        "phrase": "Computer",
        "packet_base64": "SEtXUDQ=",
        "threshold": 0.34,
    }

    # Second pass: respeaker now reports "Computer", voice_pe_1 came online with default "Okay Haus".
    # renamed_sat already pushed once -> must NOT spam!
    phrase_state["hark_respeaker_ab12cd"] = "Computer"
    phrase_state["voice_pe_1"] = "Okay Haus"
    r2 = syncer.sync_once()
    assert r2.pushed == ["voice_pe_1_set_hark_wake_word"]
    assert set(r2.skipped_in_sync) == {
        "hark_respeaker_ab12cd_set_hark_wake_word",
        "renamed_sat_set_hark_wake_word",
    }

    # Third pass: respeaker rebooted and reverted to default "Okay Haus" -> re-sync automatically!
    phrase_state["hark_respeaker_ab12cd"] = "Okay Haus"
    phrase_state["voice_pe_1"] = "Computer"
    r3 = syncer.sync_once()
    assert r3.pushed == ["hark_respeaker_ab12cd_set_hark_wake_word"]
    assert set(r3.skipped_in_sync) == {
        "voice_pe_1_set_hark_wake_word",
        "renamed_sat_set_hark_wake_word",
    }


def test_syncer_handles_api_unavailable_gracefully():
    def failing_urlopen(_req, timeout=15.0):
        raise urllib.error.URLError("connection refused")

    logs: list[str] = []
    syncer = EspHomePhraseSyncer(
        phrase="Okay Haus",
        packet_base64="SEtXUDQ=",
        threshold=0.34,
        token="test-token",
        logger=logs.append,
        urlopen=failing_urlopen,
    )
    r1 = syncer.sync_once()
    r2 = syncer.sync_once()
    assert "api" in r1.errors
    assert "api" in r2.errors
    # Deduplicates repeated error log lines while HA Core is still booting
    assert len(logs) == 1


def test_invalid_phrase_does_not_block_satellite_sync():
    """Regression (HAOS 0.5.0 staging): one invalid add-on phrase aborted the whole ESP32 sync."""
    from hark.esp_sync import primary_phrase_from_specs

    phrase, total = primary_phrase_from_specs(["Ok@y!!", "Okay Haus:de", "Hey Jarvis:en", "Okay Haus:de"])
    assert (phrase, total) == ("Okay Haus", 2)


def test_syncer_pushes_new_threshold_once_then_keeps_manual_tweaks():
    """Regression (HAOS 0.5.0 staging): a new preset threshold never reached a satellite that
    already had the same phrase, because only the phrase was compared."""
    states = {"phrase": "Okay Haus", "threshold": "0.65"}
    posts: list[dict] = []

    def fake_urlopen(req, timeout=15.0):
        path = req.full_url.replace("http://supervisor/core/api", "")
        if path == "/services":
            return _FakeResponse([{"domain": "esphome", "services": {"sat_set_hark_wake_word": {}}}])
        if path == "/states":
            return _FakeResponse([
                {"entity_id": "sensor.sat_hark_stage_1_phrase", "state": states["phrase"]},
                {"entity_id": "number.sat_hark_stage_1_threshold", "state": states["threshold"]},
            ])
        posts.append(json.loads(req.data.decode("utf-8")))
        return _FakeResponse([])

    syncer = EspHomePhraseSyncer(phrase="Okay Haus", packet_base64="eA==", threshold=-0.6,
                                 token="t", logger=lambda m: None, urlopen=fake_urlopen)
    assert syncer.sync_once().pushed == ["sat_set_hark_wake_word"]
    assert posts[-1]["threshold"] == -0.6
    states["threshold"] = "-0.6"
    assert syncer.sync_once().pushed == []
    states["threshold"] = "0.2"  # user tuned the number entity on the device afterwards
    assert syncer.sync_once().pushed == []
