"""Unified two-stage streaming wake-word engine.

Defaults to **Hark v0.5 (Zero-PyTorch Pure-ONNX INT8 + Pure-NumPy, 8 languages)**:
- Stage 1: Universal ~543 KB INT8-folded `HarkEspV5Encoder` running via pure-NumPy streaming
  (`NumpyEspV5Stream` + `EspV5Decoder`, ~1.5 ms / 100 ms block on CPU, zero PyTorch).
- Stage 2: Whisper-base 2.0 s audio-text verifier (`hark_v5_stage2_audio_int8.onnx`, ~25.8 MB INT8)
  with memoized `hark_v5_stage2_text.onnx` and local-RMS AGC.

Also retains backward compatibility when explicitly pointed at legacy v0.4/v0.3 `.pt` checkpoints
(lazy-importing `torch` only when legacy checkpoints are requested).
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .phrases import (
    LEGACY_LANGUAGES,
    SUPPORTED_LANGUAGES,
    _validate_phrase_text,
    parse_phrase_list,
    parse_phrase_spec,
    slugify_phrase,
    split_phrase_specs,
)

RATE = 16000

LOGGER = logging.getLogger("hark")

RELEASE_TAG = "v0.4.0-alpha"
DEFAULT_REPO = os.environ.get("HARK_MODEL_REPO", "pioborgelt/hark")
HF_REPO = os.environ.get("HARK_HF_REPO", "Pioborgelt/hark")
HF_REVISION = os.environ.get("HARK_HF_REVISION", "fdd496e10057fa06e0b19b98941656d196b0ad94")

# `sha256` pins the exact release asset produced by scripts/export_release_weights.py.
# Any file carrying a release filename (download, cache, models/) must match it.
MODEL_SPECS = {
    "stage1": {
        "filename": "hark-v4-stage1-esp-int8.pt",
        "sha256": "0ad253d91575018150ca4f4e5c8e870f84586d68485109a848775a6725b6d359",
        "local_fallbacks": [
            "models/hark-v4-stage1-esp-int8.pt",
            "artifacts/r234-esp-v4b/hark_esp_v4_best.pt",
        ],
    },
    "stage2": {
        "filename": "hark-v4-stage2-whisper.pt",
        "sha256": "599628b6e3655405dc35ade347a586b5e13ed729c81fc114edf40571a2f0b361",
        "local_fallbacks": [
            "models/hark-v4-stage2-whisper.pt",
            "artifacts/r234-v4b-whisper/hark_v4_whisper_best.pt",
        ],
    },
}

# Legacy v0.3 sensitivity presets (retained for v0.3 phoneme checkpoints & compatibility)
SENSITIVITY_PRESETS = {
    "strict": {
        "s1_threshold": -1.10,
        "v_weight": 0.50,
        "combined_threshold": 0.85,
        "short_phrase_bonus": 0.45,
    },
    "balanced": {
        "s1_threshold": -1.25,
        "v_weight": 0.50,
        "combined_threshold": 0.15,
        "short_phrase_bonus": 0.45,
    },
    "sensitive": {
        "s1_threshold": -1.45,
        "v_weight": 0.50,
        "combined_threshold": -0.45,
        "short_phrase_bonus": 0.35,
    },
}

STAGE1_GATES = {
    "min_blank_probability": 0.02,
    "min_frame_probability": 0.02,
    "min_phone_probability": 0.0005,
    "phone_margin": 0.01,
    "mean_phone_probability": 0.03,
    "max_seconds_per_phone": 0.40,
}

LANGUAGE_CALIBRATION = {
    "en": (1.25, 2.25),
    "de": (1.25, 1.45),
}


def calibrate_posteriors(lp: np.ndarray, temperature: float, offset: float) -> np.ndarray:
    x = np.asarray(lp, dtype=np.float32).copy()
    x[:, 1:] += offset
    x /= temperature
    x -= x.max(axis=1, keepdims=True)
    x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
    return np.ascontiguousarray(x, dtype=np.float32)


def slugify_phrase(phrase: str, language: str) -> str:
    # Transliterate common diacritics to readable ASCII slugs
    folded = unicodedata.normalize("NFKD", phrase.strip().lower())
    ascii_only = "".join(ch for ch in folded if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_only).strip("_")
    return f"{slug}_{language}" if slug else f"wake_{language}"


SUPPORTED_LANGUAGES = ("de", "en", "sv", "fr", "es", "it", "nl", "pl")
LEGACY_LANGUAGES = ("de", "en")
_LANG_TAG = re.compile(r"^[A-Za-z]{2,3}$")
_ALLOWED_PUNCTUATION = set(" -'\u2019.,!?")


def _validate_phrase_text(text: str, spec: str) -> str:
    """Validate wake phrase text (Latin scripts across Hark's 8 languages + digits/punctuation)."""
    phrase = " ".join(text.split())
    if not phrase:
        raise ValueError(f"Empty wake phrase in {spec!r}")
    for ch in phrase:
        if ch.isdigit() or ch in _ALLOWED_PUNCTUATION:
            continue
        if ch.isalpha() and unicodedata.name(ch, "").startswith("LATIN"):
            continue
        raise ValueError(
            f"Unsupported character {ch!r} in wake phrase {spec!r}; use Latin-script words"
        )
    if not any(ch.isalpha() for ch in phrase):
        raise ValueError(f"Wake phrase {spec!r} contains no letters")
    return phrase


def parse_phrase_spec(spec: str, default_language: str = "en") -> tuple[str, str]:
    """Parse `'Okay Haus:de'`, `'fr:Bonjour Maison'`, or `'Hey Jarvis'` -> `(phrase, lang)`.

    Accepts all 8 Hark-v4 languages (`de, en, sv, fr, es, it, nl, pl`). A trailing 2–3 letter
    tag outside `SUPPORTED_LANGUAGES` raises `ValueError` so typos are caught early.
    """
    raw = spec.strip()
    if not raw:
        raise ValueError("Empty wake phrase specification")
    if default_language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language '{default_language}' (supported: {', '.join(SUPPORTED_LANGUAGES)})"
        )
    if ":" in raw:
        text, _, tag = raw.rpartition(":")
        if _LANG_TAG.match(tag.strip()):
            lang = tag.strip().lower()
            if lang not in SUPPORTED_LANGUAGES:
                raise ValueError(
                    f"Unsupported language '{tag.strip()}' in {spec!r}; "
                    f"Hark supports {', '.join(':' + l for l in SUPPORTED_LANGUAGES)}"
                )
            return _validate_phrase_text(text, spec), lang
        tag, _, text = raw.partition(":")
        if tag.strip().lower() in SUPPORTED_LANGUAGES:
            return _validate_phrase_text(text, spec), tag.strip().lower()
    LOGGER.debug(
        'No language tag on wake phrase "%s"; using %s.',
        raw,
        default_language,
    )
    return _validate_phrase_text(raw, spec), default_language


def split_phrase_specs(raw: str | Sequence[str]) -> list[str]:
    """Split `"A:de; B:en"` strings and lists of such strings into single specs."""
    if isinstance(raw, str):
        return [part.strip() for part in re.split(r"[;\n]+", raw) if part.strip()]
    items: list[str] = []
    for entry in raw:
        items.extend(part.strip() for part in re.split(r"[;\n]+", str(entry)) if part.strip())
    return items


def parse_phrase_list(raw: str | Sequence[str], default_language: str = "en") -> list[tuple[str, str]]:
    return [parse_phrase_spec(item, default_language=default_language) for item in split_phrase_specs(raw)]


def resolve_sensitivity(
    sensitivity: str | float = "balanced",
    threshold_override: float | None = None,
    *,
    v4: bool = True,
    v5: bool = False,
) -> dict[str, float]:
    if v5:
        from .v5_runtime import resolve_v5_sensitivity

        return resolve_v5_sensitivity(sensitivity, threshold_override=threshold_override)
    if v4:
        from .v4_runtime import resolve_v4_sensitivity

        return resolve_v4_sensitivity(sensitivity, threshold_override=threshold_override)
    if isinstance(sensitivity, str) and sensitivity in SENSITIVITY_PRESETS:
        cfg = dict(SENSITIVITY_PRESETS[sensitivity])
    else:
        try:
            val = float(sensitivity)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"sensitivity must be one of {tuple(SENSITIVITY_PRESETS)} or a float in [0.0, 1.0]"
            ) from exc
        val = max(0.0, min(1.0, val))
        cfg = {
            "s1_threshold": -1.05 - 0.50 * val,
            "v_weight": 0.50,
            "combined_threshold": 1.00 - 1.70 * val,
            "short_phrase_bonus": 0.45 - 0.15 * val,
        }
    if threshold_override is not None:
        cfg["combined_threshold"] = float(threshold_override)
        cfg["short_phrase_bonus"] = 0.0
    return cfg


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class ChecksumError(ValueError):
    """A release checkpoint does not match its pinned SHA256."""


def _check_release_file(key: str, path: Path) -> None:
    """Files carrying a release filename must be byte-identical to the pinned asset."""
    spec = MODEL_SPECS[key]
    if path.name != spec["filename"] or not spec.get("sha256"):
        return
    actual = _sha256(path)
    if actual != spec["sha256"]:
        raise ChecksumError(
            f"{key} checkpoint {path} has sha256 {actual}, expected {spec['sha256']}"
        )


def _finish_download(tmp: Path, dest: Path, expected_sha256: str | None) -> Path:
    if expected_sha256:
        actual = _sha256(tmp)
        if actual != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise ChecksumError(
                f"Downloaded {dest.name} has sha256 {actual}, expected {expected_sha256}"
            )
    tmp.replace(dest)
    return dest


def assert_weights_only(path: str | Path) -> None:
    """Refuse checkpoints that need arbitrary pickled objects (code execution on load)."""
    import torch

    try:
        torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"Checkpoint {path} is not loadable with torch.load(weights_only=True); "
            "refusing to unpickle arbitrary objects"
        ) from exc


def _download_url(url: str, dest: Path, expected_sha256: str | None, token: str | None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "hark-ww/0.4"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    LOGGER.info("Downloading %s ...", url)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as dl, open(tmp, "wb") as out:
        while chunk := dl.read(1024 * 256):
            out.write(chunk)
    return _finish_download(tmp, dest, expected_sha256)


def _download_release_asset(
    repo: str, tag: str, filename: str, dest: Path, expected_sha256: str | None = None
) -> Path:
    """Fetch a weight file from Hugging Face (pinned revision), else from the GitHub release."""
    hf_url = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{filename}"
    try:
        return _download_url(hf_url, dest, expected_sha256, os.environ.get("HF_TOKEN"))
    except ChecksumError:
        raise
    except Exception as exc:
        LOGGER.warning("Hugging Face download failed (%s); trying GitHub release", exc)
    return _download_github_asset(repo, tag, filename, dest, expected_sha256)


def _download_github_asset(
    repo: str, tag: str, filename: str, dest: Path, expected_sha256: str | None = None
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    url = f"https://github.com/{repo}/releases/download/{tag}/{filename}"
    LOGGER.info("Downloading %s from %s ...", filename, url)

    headers = {"User-Agent": "hark-ww/0.4"}
    if token:
        import json as _json

        api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
        req = urllib.request.Request(
            api_url,
            headers={**headers, "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                rel = _json.loads(resp.read().decode("utf-8"))
            asset_url = next((a["url"] for a in rel.get("assets", []) if a["name"] == filename), None)
            if asset_url:
                dl_req = urllib.request.Request(
                    asset_url,
                    headers={
                        **headers,
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/octet-stream",
                    },
                )
                with urllib.request.urlopen(dl_req, timeout=180) as dl, open(tmp, "wb") as out:
                    while chunk := dl.read(1024 * 256):
                        out.write(chunk)
                return _finish_download(tmp, dest, expected_sha256)
        except Exception as exc:
            LOGGER.debug("GitHub API asset lookup fallback (%s), trying direct URL...", exc)

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as dl, open(tmp, "wb") as out:
        while chunk := dl.read(1024 * 256):
            out.write(chunk)
    return _finish_download(tmp, dest, expected_sha256)


def resolve_checkpoint(
    key: str,
    explicit_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Locate a single checkpoint (`stage1` or `stage2`) locally or download from Releases."""
    env_var = "HARK_STAGE1_MODEL" if key == "stage1" else "HARK_STAGE2_MODEL"
    explicit = explicit_path or os.environ.get(env_var)
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Configured {key} checkpoint not found: {p}")
        return p

    cache_root = Path(
        cache_dir
        or os.environ.get("HARK_CACHE_DIR")
        or (Path.home() / ".cache" / "hark" / RELEASE_TAG)
    )
    spec = MODEL_SPECS[key]
    found = next((Path(cand) for cand in spec["local_fallbacks"] if Path(cand).is_file()), None)
    if found is not None:
        _check_release_file(key, found)
        return found
    cached = cache_root / spec["filename"]
    if cached.is_file():
        try:
            _check_release_file(key, cached)
            return cached
        except ChecksumError as exc:
            LOGGER.warning("%s; downloading again", exc)
            cached.unlink(missing_ok=True)
    return _download_release_asset(
        DEFAULT_REPO, RELEASE_TAG, spec["filename"], cached, spec.get("sha256")
    )


def resolve_checkpoints(
    stage1_path: str | Path | None = None,
    stage2_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Locate Stage-1 and Stage-2 checkpoints locally or download from Releases."""
    return (
        resolve_checkpoint("stage1", stage1_path, cache_dir=cache_dir),
        resolve_checkpoint("stage2", stage2_path, cache_dir=cache_dir),
    )


@dataclass(frozen=True)
class EnrolledPhrase:
    name: str
    phrase: str
    language: str
    ipa_variants: tuple[str, ...]
    stage1_token_sets: tuple[tuple[int, ...], ...]
    stage2_token_sets: tuple[tuple[int, ...], ...]
    s1_threshold: float
    v_weight: float
    combined_threshold: float
    temperature: float
    offset: float
    hkwp4_packet: bytes | None = None
    hkwp4_unpacked: dict | None = None
    engine_version: str = "v4"


@dataclass
class PendingCandidate:
    target: EnrolledPhrase
    end_frame: int
    start_frame: int
    s1_score: float
    rms_dbfs: float


class HarkEngine:
    """Shared read-only Stage-1 + Stage-2 model holder; spawns lightweight streaming sessions.

    Defaults to Zero-PyTorch Hark v0.5 (`HarkV5Engine`) when no legacy `.pt` checkpoint paths are
    configured. Pass `stage1_checkpoint` / `stage2_checkpoint` to load legacy v0.4 or v0.3 weights.
    """

    def __init__(
        self,
        stage1_checkpoint: str | Path | None = None,
        stage2_checkpoint: str | Path | None = None,
        device: str = "cpu",
        threads: int | None = None,
        cache_dir: str | Path | None = None,
        v5_release: str | Path | None = None,
        esp_profile: str = "h208",
    ):
        legacy_requested = bool(
            stage1_checkpoint
            or stage2_checkpoint
            or os.environ.get("HARK_STAGE1_MODEL")
            or os.environ.get("HARK_STAGE2_MODEL")
        )
        if v5_release is not None or not legacy_requested:
            from .v5_runtime import HarkV5Engine, resolve_v5_release_dir

            default_v_threads = int(os.environ.get("HARK_VERIFIER_THREADS", "2"))
            self.verifier_threads = max(1, int(threads) if threads is not None and threads > 0 else default_v_threads)
            v5_dir = resolve_v5_release_dir(
                v5_release,
                cache_dir=cache_dir,
                esp_profile=esp_profile,
                log=LOGGER.info,
            )
            self._v5 = HarkV5Engine(v5_dir, esp_profile=esp_profile, verifier_threads=self.verifier_threads)
            self.is_v5 = True
            self.is_v4 = False
            self.device = device
            self.release_dir = v5_dir
            self.stage1_path = v5_dir / f"hark_esp_v5_{self._v5.esp_profile}_int8.bin"
            self.stage2_path = v5_dir / "hark_v5_stage2_audio_int8.onnx"
            self.bins = int(self._v5.esp_bin["bins"])
            return

        import torch
        from .esp_v4_model import ESP_V4_KIND, CausalLogMelNorm48, load_esp_v4_checkpoint
        from .v4_runtime import cache_text_encoder
        from .v4_whisper_verifier import V4_VERIFIER_KIND, load_v4_checkpoint

        self._v5 = None
        self.is_v5 = False
        s1_path, s2_path = resolve_checkpoints(stage1_checkpoint, stage2_checkpoint, cache_dir=cache_dir)
        for path in (s1_path, s2_path):
            assert_weights_only(path)
        self.device = device
        self.stage1_path = s1_path
        self.stage2_path = s2_path

        # Peek checkpoint kinds to choose Hark-v4 (phoneme-free) vs legacy v0.3 (phoneme-CTC)
        s1_peek = torch.load(s1_path, map_location="cpu", weights_only=True)
        s2_peek = torch.load(s2_path, map_location="cpu", weights_only=True)
        is_v4_s1 = s1_peek.get("model_kind") == ESP_V4_KIND
        is_v4_s2 = s2_peek.get("model_kind") == V4_VERIFIER_KIND
        del s1_peek, s2_peek

        if is_v4_s1 != is_v4_s2:
            raise ValueError(
                f"Mismatched Stage-1/Stage-2 checkpoint generations "
                f"(stage1 v4={is_v4_s1}, stage2 v4={is_v4_s2})"
            )

        self.is_v4 = is_v4_s1
        if self.is_v4:
            # Stage 1 runs in pure NumPy (single-threaded); verifier uses `verifier_threads` per candidate.
            torch.set_num_threads(1)
            default_v_threads = int(os.environ.get("HARK_VERIFIER_THREADS", "2"))
            self.verifier_threads = max(1, int(threads) if threads is not None and threads > 0 else default_v_threads)
            self.stage1, self.v4_compiler, self.s1_ck = load_esp_v4_checkpoint(
                s1_path, device=device, simulate_int8=True
            )
            self.bins = int(self.s1_ck.get("bins", 48))
            self.v4_front = CausalLogMelNorm48(n_mels=self.bins)
            self.verifier, self.s2_ck = load_v4_checkpoint(s2_path, device=device)
            cache_text_encoder(self.verifier)
            self.s1_vocab = None
            self.s2_vocab = None
            self.s1_text_ver = "utf8-v4"
            self.s2_text_ver = "utf8-v4"
            self._warm_feats = None
            self._warm_state = None
            # Warm CPU kernels once at startup so the first wake word has no cold-start spike.
            with torch.inference_mode():
                self.verifier.score_snippets_for_phrase(
                    np.zeros((1, 32000), dtype=np.float32), "hey jarvis", device=self.device
                )
        else:
            if threads is not None and threads > 0:
                torch.set_num_threads(int(threads))
            from .residual_acoustic_model import load_model
            from .verifier import load_verifier

            self.stage1, self.s1_ck = load_model(str(s1_path), device=device)
            self.stage1.eval()
            self.verifier, self.s2_ck = load_verifier(str(s2_path), device=device)
            self.verifier.eval()
            self.bins = int(self.s1_ck.get("bins", 64))
            self.s1_vocab = self.s1_ck["vocab"]
            self.s2_vocab = self.s2_ck["vocab"]
            self.s1_text_ver = self.s1_ck.get("text_version", "espeak-case-v2")
            self.s2_text_ver = self.s2_ck.get("text_version", "espeak-case-v2")
            self._warm_feats, self._warm_state = self._build_warm_state()

    def _build_warm_state(self) -> tuple[np.ndarray, object]:
        import torch
        from .audio import FeatureStream

        with torch.no_grad():
            rng = np.random.RandomState(0)
            lead_in = (rng.randn(int(RATE * 0.48)) * 1e-4).astype(np.float32)
            fs = FeatureStream(self.bins)
            feats = fs.push(lead_in)
            _, state = self.stage1(feats[None].to(self.device), None)
            return feats.detach().cpu().numpy().astype(np.float32), state

    def clone_warm_state(self):
        import torch

        st = self._warm_state
        if st is None:
            return None
        if isinstance(st, torch.Tensor):
            return st.clone()
        if isinstance(st, dict):
            out = {}
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    out[k] = v.clone()
                elif isinstance(v, list):
                    out[k] = [t.clone() for t in v]
                else:
                    out[k] = self._clone_nested(v)
            return out
        return st

    @staticmethod
    def _clone_nested(obj):
        import torch

        if isinstance(obj, torch.Tensor):
            return obj.clone()
        if isinstance(obj, dict):
            return {k: HarkEngine._clone_nested(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [HarkEngine._clone_nested(x) for x in obj]
        return obj

    def enroll(
        self,
        phrase: str,
        language: str = "en",
        name: str | None = None,
        sensitivity: str | float = "balanced",
        threshold_override: float | None = None,
        multi_pronunciation: bool = True,
        s1_threshold_override: float | None = None,
        v_weight_override: float | None = None,
    ):
        """Compile a wake phrase.

        `threshold_override` replaces the combined threshold of the preset, `s1_threshold_override` the
        Stage-1 gate (lower = more candidates reach Stage 2), `v_weight_override` the Stage-2 weight.
        """
        if self.is_v5:
            if language not in SUPPORTED_LANGUAGES:
                raise ValueError(
                    f"Unsupported language '{language}' (expected one of {SUPPORTED_LANGUAGES})"
                )
            return self._v5.enroll(
                phrase,
                name=name,
                language=language,
                sensitivity=sensitivity,
                threshold_override=threshold_override,
                s1_threshold_override=s1_threshold_override,
                v_weight_override=v_weight_override,
            )
        if self.is_v4:
            from .v4_runtime import compile_v4_phrase, resolve_v4_sensitivity
            from .v4_whisper_verifier import normalize_phrase_v4

            if language not in SUPPORTED_LANGUAGES:
                raise ValueError(
                    f"Unsupported language '{language}' (expected one of {SUPPORTED_LANGUAGES})"
                )
            cfg = resolve_v4_sensitivity(sensitivity, threshold_override=threshold_override)
            if s1_threshold_override is not None:
                cfg["s1_threshold"] = float(s1_threshold_override)
            if v_weight_override is not None:
                cfg["v_weight"] = float(v_weight_override)
            norm = normalize_phrase_v4(phrase)
            if not norm:
                raise ValueError(f"Empty wake phrase {phrase!r}")
            raw_pkt, unpacked = compile_v4_phrase(self.stage1, self.v4_compiler, phrase)
            char_len = int(unpacked["L"])
            short_guard = cfg["short_phrase_bonus"] if char_len <= 6 else 0.0
            enrolled = EnrolledPhrase(
                name=name or slugify_phrase(phrase, language),
                phrase=phrase.strip(),
                language=language,
                ipa_variants=(),
                stage1_token_sets=(),
                stage2_token_sets=(),
                s1_threshold=float(cfg["s1_threshold"]),
                v_weight=float(cfg["v_weight"]),
                combined_threshold=round(float(cfg["combined_threshold"] + short_guard), 4),
                temperature=1.0,
                offset=0.0,
                hkwp4_packet=raw_pkt,
                hkwp4_unpacked=unpacked,
                engine_version="v4",
            )
            LOGGER.info(
                'Enrolled v4 phrase="%s" lang=%s name=%s chars=%d packet=%dB s1_th=%.2f comb_th=%.2f',
                enrolled.phrase,
                enrolled.language,
                enrolled.name,
                char_len,
                len(raw_pkt),
                enrolled.s1_threshold,
                enrolled.combined_threshold,
            )
            return enrolled

        # Legacy v0.3 phoneme-CTC enrollment
        if language not in LEGACY_LANGUAGES:
            raise ValueError(f"Legacy v0.3 engine supports only {LEGACY_LANGUAGES}, got '{language}'")
        from .text import encode, encode_multi

        cfg = resolve_sensitivity(sensitivity, threshold_override=threshold_override, v4=False)
        if s1_threshold_override is not None:
            cfg["s1_threshold"] = float(s1_threshold_override)
        if v_weight_override is not None:
            cfg["v_weight"] = float(v_weight_override)
        if language == "en" and multi_pronunciation:
            s1_seqs = encode_multi(phrase, "en", self.s1_vocab, self.s1_text_ver, "espeak-v1")
            s2_seqs = encode_multi(phrase, "en", self.s2_vocab, self.s2_text_ver, "espeak-v1")
        elif language == "de" and multi_pronunciation:
            s1_seqs = [encode(phrase, "de", self.s1_vocab, self.s1_text_ver, "espeak-v1")]
            s2_seqs = [encode(phrase, "de", self.s2_vocab, self.s2_text_ver, "espeak-v1")]
            s1_lex = encode(phrase, "de", self.s1_vocab, self.s1_text_ver, "de-lexicon-v1")
            s2_lex = encode(phrase, "de", self.s2_vocab, self.s2_text_ver, "de-lexicon-v1")
            if s1_lex not in s1_seqs:
                s1_seqs.append(s1_lex)
            if s2_lex not in s2_seqs:
                s2_seqs.append(s2_lex)
        else:
            s1_seqs = [encode(phrase, language, self.s1_vocab, self.s1_text_ver, "espeak-v1")]
            s2_seqs = [encode(phrase, language, self.s2_vocab, self.s2_text_ver, "espeak-v1")]

        inv = {idx: sym for sym, idx in self.s1_vocab.items()}
        ipa_variants = tuple("".join(inv[t] for t in seq) for seq in s1_seqs)
        min_len = min(len(seq) for seq in s1_seqs)
        short_guard = cfg["short_phrase_bonus"] if min_len <= 5 else 0.0
        temp, offset = LANGUAGE_CALIBRATION[language]

        enrolled = EnrolledPhrase(
            name=name or slugify_phrase(phrase, language),
            phrase=phrase.strip(),
            language=language,
            ipa_variants=ipa_variants,
            stage1_token_sets=tuple(tuple(int(t) for t in seq) for seq in s1_seqs),
            stage2_token_sets=tuple(tuple(int(t) for t in seq) for seq in s2_seqs),
            s1_threshold=float(cfg["s1_threshold"]),
            v_weight=float(cfg["v_weight"]),
            combined_threshold=round(float(cfg["combined_threshold"] + short_guard), 4),
            temperature=temp,
            offset=offset,
            engine_version="v3",
        )
        LOGGER.info(
            'Enrolled v0.3 phrase="%s" lang=%s name=%s ipa=%s threshold=%.2f',
            enrolled.phrase,
            enrolled.language,
            enrolled.name,
            ["/" + v + "/" for v in enrolled.ipa_variants],
            enrolled.combined_threshold,
        )
        return enrolled

    def create_stream(
        self,
        targets,
        cooldown_seconds: float = 1.2,
        lookahead_frames: int = 16,
        on_near_miss: Callable[[dict], None] | None = None,
    ):
        if self.is_v5:
            return self._v5.create_stream(
                targets=targets,
                cooldown_seconds=cooldown_seconds,
                on_near_miss=on_near_miss,
            )
        if self.is_v4:
            from .v4_runtime import V4_POST_FRAMES, HarkV4Stream

            return HarkV4Stream(
                engine=self,
                targets=targets,
                cooldown_seconds=cooldown_seconds,
                post_frames=V4_POST_FRAMES,
                on_near_miss=on_near_miss,
            )
        return HarkStream(
            engine=self,
            targets=targets,
            cooldown_seconds=cooldown_seconds,
            lookahead_frames=lookahead_frames,
            on_near_miss=on_near_miss,
        )


class HarkStream:
    """Legacy v0.3 stateful streaming session for one audio stream (supports 1..N enrolled phrases)."""

    def __init__(
        self,
        engine: HarkEngine,
        targets: Sequence[EnrolledPhrase],
        cooldown_seconds: float = 1.2,
        lookahead_frames: int = 16,
        max_ring_frames: int = 350,
        on_near_miss: Callable[[dict], None] | None = None,
    ):
        if not targets:
            raise ValueError("At least one EnrolledPhrase target is required")
        self.engine = engine
        self.targets = list(targets)
        self.cooldown_frames = max(1, int(round(cooldown_seconds / 0.02)))
        self.lookahead_frames = max(4, int(lookahead_frames))
        self.max_ring_frames = max(120, int(max_ring_frames))
        self.on_near_miss = on_near_miss
        self.reset()

    def reset(self) -> None:
        from .audio import FeatureStream
        from .supported_detect import Matcher

        self.frontend = FeatureStream(self.engine.bins)
        self.state = self.engine.clone_warm_state()
        self.global_frame = 0
        warm_f = self.engine._warm_feats.copy()
        self.ring_start_frame = -len(warm_f)
        self.feat_ring = warm_f
        self.audio_ring = np.zeros(0, dtype=np.float32)
        self.max_audio_samples = RATE * 6
        self.matchers = {
            t.name: [
                Matcher(
                    np.asarray(tok, dtype=np.int64),
                    threshold=t.s1_threshold,
                    cooldown=0.45,
                    **STAGE1_GATES,
                )
                for tok in t.stage1_token_sets
            ]
            for t in self.targets
        }
        self.pending: dict[str, PendingCandidate] = {}
        self.last_emitted_frame: dict[str, int] = {t.name: -100000 for t in self.targets}

    def push_pcm16(self, pcm_bytes: bytes) -> list[dict]:
        if not pcm_bytes:
            return []
        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        return self.push(samples)

    def push(self, samples: np.ndarray) -> list[dict]:
        import torch

        with torch.no_grad():
            x = np.asarray(samples, dtype=np.float32).reshape(-1)
            if x.size == 0:
                return []
            rms = float(np.sqrt(np.mean(np.square(x)) + 1e-12))
            rms_dbfs = round(20.0 * math.log10(max(rms, 1e-6)), 1)

            self.audio_ring = np.concatenate([self.audio_ring, x])
            if self.audio_ring.size > self.max_audio_samples:
                self.audio_ring = self.audio_ring[-self.max_audio_samples :]

            feats = self.frontend.push(x)
            if len(feats) == 0:
                return []

            feats_np = feats.detach().cpu().numpy().astype(np.float32)
            self.feat_ring = np.concatenate([self.feat_ring, feats_np], axis=0)
            if self.feat_ring.shape[0] > self.max_ring_frames:
                drop = self.feat_ring.shape[0] - self.max_ring_frames
                self.feat_ring = self.feat_ring[drop:]
                self.ring_start_frame += drop

            lp_t, self.state = self.engine.stage1(feats[None].to(self.engine.device), self.state)
            raw_lp = lp_t[0].detach().cpu().numpy().astype(np.float32)

            calibrated_cache: dict[tuple[float, float], np.ndarray] = {}
            for target in self.targets:
                cal_key = (target.temperature, target.offset)
                cal_lp = calibrated_cache.get(cal_key)
                if cal_lp is None:
                    cal_lp = calibrate_posteriors(raw_lp, target.temperature, target.offset)
                    calibrated_cache[cal_key] = cal_lp

                t_matchers = self.matchers[target.name]
                for local_i in range(len(cal_lp)):
                    frame_idx = self.global_frame + local_i
                    frame_lp = cal_lp[local_i]
                    for m in t_matchers:
                        ev = m.push(frame_lp)
                        if ev is not None:
                            start_frame = int(round(ev["start"] / 0.02))
                            s1_score = float(ev["score"])
                            prev = self.pending.get(target.name)
                            if prev is None or s1_score > prev.s1_score:
                                self.pending[target.name] = PendingCandidate(
                                    target=target,
                                    end_frame=frame_idx,
                                    start_frame=start_frame,
                                    s1_score=s1_score,
                                    rms_dbfs=rms_dbfs,
                                )

            self.global_frame += len(raw_lp)
            return self._evaluate_ready(force=False)

    def flush(self) -> list[dict]:
        return self._evaluate_ready(force=True)

    def _evaluate_ready(self, force: bool = False) -> list[dict]:
        import torch

        with torch.no_grad():
            if not self.pending:
                return []
            ready_names = [
                name
                for name, cand in self.pending.items()
                if force or self.global_frame >= cand.end_frame + self.lookahead_frames
            ]
            if not ready_names:
                return []

            from .verifier import score_trigger_queries

            queries = []
            cand_list = []
            for name in ready_names:
                cand = self.pending.pop(name)
                if cand.end_frame - self.last_emitted_frame[name] <= self.cooldown_frames:
                    continue
                local_end = cand.end_frame - self.ring_start_frame
                local_start = cand.start_frame - self.ring_start_frame
                if local_end < 2 or self.feat_ring.shape[0] < 6:
                    continue
                q = (local_end, max(0, local_start), cand.target.stage2_token_sets)
                queries.append(q)
                cand_list.append((cand, q))

            if not queries:
                return []

            scores = score_trigger_queries(
                self.engine.verifier,
                self.feat_ring,
                queries,
                is_features=True,
                device=self.engine.device,
            )

            detections: list[dict] = []
            for cand, q in cand_list:
                s2_logit = float(scores.get(q, -20.0))
                vw = cand.target.v_weight
                combined = (1.0 - vw) * cand.s1_score + vw * s2_logit
                info = {
                    "name": cand.target.name,
                    "phrase": cand.target.phrase,
                    "language": cand.target.language,
                    "time": round(0.025 + cand.end_frame * 0.02, 3),
                    "start": round(cand.start_frame * 0.02, 3),
                    "s1_score": round(cand.s1_score, 3),
                    "s2_logit": round(s2_logit, 3),
                    "combined_score": round(combined, 3),
                    "threshold": cand.target.combined_threshold,
                    "rms_dbfs": cand.rms_dbfs,
                }
                if combined >= cand.target.combined_threshold:
                    self.last_emitted_frame[cand.target.name] = cand.end_frame
                    detections.append(info)
                elif self.on_near_miss is not None:
                    self.on_near_miss(info)
            return detections
