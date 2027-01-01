"""`HarkEngine.enroll` must hand Stage-1 and weight overrides to the v0.5/v0.6 runtime."""
from __future__ import annotations

import inspect

import pytest

from hark.streaming import HarkEngine
from hark.v5_runtime import HarkV5Engine


class _Recorder:
    """Stands in for `HarkV5Engine`, so the test needs no release weights."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def enroll(self, phrase, **kwargs):
        inspect.signature(HarkV5Engine.enroll).bind(None, phrase, **kwargs)  # the real runtime must accept it
        self.calls.append((phrase, kwargs))
        return phrase


@pytest.fixture
def engine():
    eng = HarkEngine.__new__(HarkEngine)
    eng.is_v5, eng.is_v4, eng._v5 = True, False, _Recorder()
    return eng


def test_overrides_reach_the_runtime(engine):
    engine.enroll("Elektra", language="de", s1_threshold_override=-0.9, v_weight_override=0.6)
    _, kwargs = engine._v5.calls[0]
    assert kwargs["s1_threshold_override"] == -0.9
    assert kwargs["v_weight_override"] == 0.6


def test_presets_stay_in_charge_without_overrides(engine):
    engine.enroll("Elektra", language="de")
    _, kwargs = engine._v5.calls[0]
    assert kwargs["s1_threshold_override"] is None
    assert kwargs["v_weight_override"] is None
    assert kwargs["threshold_override"] is None
