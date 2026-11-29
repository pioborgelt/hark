# Wake-Word Benchmark Results (Hark v0.4)

Every Hark number below uses plain text enrollment with zero audio samples of the target wake word and uninterrupted continuous streaming (the state is never reset between clips).

For v0.4, Hark ships with a 543 KB INT8 streaming Stage 1 encoder and a Whisper-base Stage 2 verifier, both working directly on raw UTF-8 text across 8 languages with no eSpeak.

---

## 1. OpenVoiceOS Streaming Benchmark (Home Assistant Wake Words)

Evaluated on OpenVoiceOS/ww-stream-bench: 10 hours of continuous negative English audio and 400 triggers per wake phrase. This compares zero-shot Hark v0.4 directly against Open Home Foundation's pre-trained microWakeWord v2 models and their two-stage microWakeWord + Parakeet TDT-CTC 110M verifier stack.

![OpenVoiceOS Streaming Benchmark](charts/ovos_ohf_bench.png)

### Okay Nabu (400 triggers vs 10h continuous negatives)

| Engine | Type | 0.0 FA/h | 0.1 FA/h | 0.2 FA/h | 0.5 FA/h |
|---|---|---:|---:|---:|---:|
| **Hark v0.4** | Zero-shot text (8 languages) | **81.3%** (325) | **82.5%** (330) | **82.5%** (330) | **82.5%** (330) |
| OHF microWakeWord + Parakeet 110M | Pre-trained fixed word | 59.5% (238) | 62.3% (249) | 62.8% (251) | 62.8% (251) |
| Hark Stage 1 + OHF Parakeet 110M | Zero-shot text (EN only) | 56.5% (226) | 59.8% (239) | 59.8% (239) | 62.8% (251) |
| microWakeWord v2 standalone | Pre-trained fixed word | 54.3% (217) | 54.8% (219) | 55.5% (222) | 58.3% (233) |

### Hey Mycroft (400 triggers vs 10h continuous negatives)

| Engine | Type | 0.0 FA/h | 0.1 FA/h | 0.2 FA/h | 0.5 FA/h |
|---|---|---:|---:|---:|---:|
| **Hark v0.4** | Zero-shot text (8 languages) | **81.3%** (325) | **83.5%** (334) | **84.0%** (336) | **85.3%** (341) |
| OHF microWakeWord + Parakeet 110M | Pre-trained fixed word | 68.0% (272) | 68.3% (273) | 68.5% (274) | 68.5% (274) |
| Hark Stage 1 + OHF Parakeet 110M | Zero-shot text (EN only) | 50.3% (201) | 58.8% (235) | 58.8% (235) | 60.5% (242) |
| microWakeWord v2 standalone | Pre-trained fixed word | 0.0% (0) | 43.0% (172) | 45.3% (181) | 55.5% (222) |

### Hey Jarvis (400 triggers vs 10h continuous negatives)

| Engine | Type | 0.0 FA/h | 0.1 FA/h | 0.2 FA/h | 0.5 FA/h |
|---|---|---:|---:|---:|---:|
| **Hark v0.4** | Zero-shot text (8 languages) | 77.5% (310) | 77.5% (310) | 78.3% (313) | 78.8% (315) |
| OHF microWakeWord + Parakeet 110M | Pre-trained fixed word | **90.3%** (361) | **90.3%** (361) | **90.8%** (363) | **90.8%** (363) |
| microWakeWord v2 standalone | Pre-trained fixed word | 88.8% (355) | 90.0% (360) | 90.8% (363) | 90.8% (363) |

Across all three Home Assistant flagship wake words at <= 0.1 FA/h, zero-shot **Hark v0.4 averages 81.2%** (80.0% at 0.0 FA/h), ahead of OHF's pre-trained **microWakeWord + Parakeet 110M at 73.6%** (72.6% at 0.0 FA/h) and standalone **microWakeWord v2 at 62.6%** (47.7% at 0.0 FA/h).

---

## 2. Picovoice 24-Hour Wake-Word Benchmark (10 dB DEMAND Noise)

Evaluated across all 6 official benchmark wake words (alexa, computer, jarvis, smart mirror, snowboy, view glass), ~24.8 hours of continuous background speech mixed with 17 DEMAND noise environments at 10 dB SNR per word (~149 hours total), at the official ceiling of <= 0.1 FA/hour (<= 2.4 FA/24h).

![24h Wake-Word Benchmark at 10 dB Noise](charts/wwb_10db_pareto.png)

| Engine | Enrollment / Type | Languages | Hit Rate @ 10 dB (<= 2.4 FA/24h) | Miss Rate @ 10 dB |
|---|---|---|---:|---:|
| **Hark v0.4** | **Zero-Shot Text (543 KB INT8 S1 + Whisper S2)** | **8 languages** | **87.67%** | **12.33%** |
| Hark v0.3 | Zero-Shot Text (8.7 MB GRU S1 + eSpeak) | EN + DE | 78.14% *(91.01% clean)* | 21.86% |
| Hark v0.3 Stage-1 Only | Zero-Shot Text (Causal GRU) | EN + DE | 66.72% | 33.28% |
| Kitt.ai Snowboy | Recorded Audio Templates | Template | 68.10% *(published)* | 31.90% |
| sherpa-onnx 3.3M (Zipformer KWS) | Zero-Shot Text (Open-Source) | EN only | 66.00% | 34.00% |
| CMU PocketSphinx 5.1.1 | Open-Vocab CMUdict (Open-Source) | EN | 48.00% *(published)* | 52.00% |
| Vosk 0.3.45 (small-en-us-0.15) | Open-Vocab ASR Grammar | EN, DE | 32.69% *(4/6 words exceed FA cap)* | 67.31% |
| openWakeWord 0.6.0 | Fixed Pre-Trained Single-Word ONNX | Fixed EN | alexa 87.9%, jarvis 63.3%, computer 0.0% | *(3/6 unavailable)* |
| microWakeWord 2.5.0 | Fixed Pre-Trained Single-Word TFLite | Fixed EN | alexa 89.5% | *(5/6 unavailable)* |
| Picovoice Porcupine v4 | Closed-Source Fixed Per-Word Models | Proprietary | 97.30% *(published)* | 2.70% |

Note: with the tight ESP32 Wi-Fi wake cap (<= 4,500 Stage-1 proposals per 24h), the exact same v0.4 weights score **75.14%** at 10 dB. Lifting that Stage-1 cap for server-side evaluation lets Stage 2 Whisper verify the harder noisy English words and pushes the 6-word average to **87.67%** (86.40% when sweeping s1 in 0.20..0.34, and 85.51% at a single fixed s1=0.20).

### Per-Keyword Hit Rates at 10 dB SNR (<= 0.1 FA/hour)

![Per-Keyword Hit Rate in 10 dB Noise](charts/wwb_words_10db.png)

| Keyword | **Hark v0.4 (10 dB)** | Hark v0.3 (10 dB) | sherpa-onnx 3.3M (10 dB) | openWakeWord 0.6 | microWakeWord 2.5 | Vosk 0.3.45 |
|---|---:|---:|---:|---:|---:|---:|
| snowboy | **96.8%** | 83.5% | 69.3% | n/a | n/a | 97.5% |
| view glass | **95.0%** | 79.2% | 57.1% | n/a | n/a | 0.0% *(>2.4 FA)* |
| smart mirror | **86.2%** | 85.1% | 66.1% | n/a | n/a | 98.6% |
| alexa | **84.1%** | 78.4% | 82.9% | 87.9% *(fixed)* | 89.5% *(fixed)* | 0.0% *(>2.4 FA)* |
| computer | **83.0%** | 64.2% | 63.3% | 0.0% *(>2.4 FA)* | n/a | 0.0% *(>2.4 FA)* |
| jarvis | **81.0%** | 78.4% | 57.6% | 63.3% *(fixed)* | n/a | 0.0% *(>2.4 FA)* |
| **6-Word Mean** | **87.7%** | **78.1%** | **66.0%** | *partial (3/6)* | *partial (1/6)* | **32.7%** |

### Stage-2 Head-to-Head on Picovoice WWB (Hark Whisper-Base vs OHF Parakeet 110M)

Both Stage-2 verifiers scored the exact same Stage-1 proposals from Hark v0.4's 543 KB encoder (capped at <= 3,000 proposals per word so Parakeet could run on CPU in reasonable time):

| Keyword | **Hark v0.4 (Whisper-base, 8 lang) @ 2.4 FA** | OHF Parakeet 110M (EN only) @ 2.4 FA |
|---|---:|---:|
| smart mirror | 85.4% | 88.4% |
| snowboy | 84.8% | 85.0% |
| view glass | 78.7% | 79.0% |
| alexa | **68.6%** | 67.9% |
| jarvis | 63.0% | 66.7% |
| computer | 53.5% | 53.8% |
| **6-Word Mean** | **72.3%** *(68.8% @ 0 FA)* | **73.5%** *(73.4% @ 0 FA)* |

---

## 3. PAI-Bench ("Okay PAI" / "Hey PAI" vs 28.2h Continuous Negatives)

Evaluated across clean speech, reverberant rooms, 10 dB and 0 dB music interference, and embedded continuous-speech contexts against 28.2 hours of continuous English speech, German speech, and full music tracks.

### PAI-Bench German (1,020 positive trials, 204 per condition)

![PAI-Bench German](charts/pai_bench_de_pareto.png)

| Engine | 0 FA in 28.2h | 1 FA | 2 FA | 5 FA | 0 dB Music (@ 0 / @ 2 / @ 5 FA) |
|---|---:|---:|---:|---:|---:|
| **Hark v0.4** | **84.2%** (859/1020) | **89.6%** (914) | **90.8%** (926) | **93.0%** (949) | **76.0% / 84.3% / 85.3%** |
| OHF FastConformer Large DE *(on Hark S1)* | 66.4% (677/1020) | 69.9% (713) | 71.5% (729) | 74.1% (756) | 49.5% / 60.8% / 62.7% |
| Hark v0.3 | 57.0% (581/1020) | 60.9% (621) | 62.8% (641) | 68.7% (701) | 42.6% / 42.6% / 50.5% |
| Vosk 0.3.45 (small-de-0.15) | *unreachable (min 5,276 FA)* | *unreachable* | *unreachable* | *unreachable* | Closed-lexicon false triggers |
| sherpa-onnx / Porcupine / openWakeWord | n/a | n/a | n/a | n/a | No zero-shot German |

### PAI-Bench English (800 positive trials for v0.4 & OHF; 820 for v0.3)

![PAI-Bench English](charts/pai_bench_en_pareto.png)

| Engine | 0 FA in 28.2h | 1 FA | 2 FA | 4-5 FA | 0 dB Music (@ 0 / @ 2 / @ 4-5 FA) |
|---|---:|---:|---:|---:|---:|
| **Hark v0.4** | 82.2% (658/800) | **92.0%** (736) | **95.1%** (761) | **96.1%** (769) | 73.8% / **88.1%** / **89.4%** |
| OHF Parakeet 110M EN *(on Hark S1)* | **90.3%** (722/800) | 91.4% (731) | 92.4% (739) | 93.3% (746) | **78.1%** / 81.3% / 81.9% |
| Hark v0.3 | 85.9% (704/820) | 89.1% (731) | 92.0% (754) | 92.8% (761) | 67.1% @ 2 FA / 70.1% @ 5 FA |
| sherpa-onnx 3.3M | 81.6% (669/820) | - | - | - | English-only model |
| Vosk 0.3.45 (small-en-us-0.15) | *unreachable (min 4 FA)* | *unreachable* | *unreachable* | 48.2% (395/820) | Confidence saturates at 1.0 |
| CMU PocketSphinx 5.1.1 | 0.0% (0/820) | 0.0% | 0.0% | 0.0% | Negative FA score exceeds positives |

---

## 4. 8-Language Zero-Shot Recall & Held-Out Reels Hard Negatives

To check that all 8 languages work on real human speech without going off on short-form video / phone speaker audio:

- **1.5h Held-Out Reels/TikTok Hard Negatives** (across all 6 WWB words): **0.0 FA/h** (0 false alarms total).
- **Real Human Zero-Shot Recall** (Common Voice 22 test clips vs held-out Reels negatives):

| Language | Test clips | Recall @ 0 Reels FA | Recall @ 0.2% Reels FPR |
|---|---:|---:|---:|
| Swedish (sv) | 55 | **96.4%** | **98.2%** |
| Dutch (nl) | 100 | **86.0%** | **86.0%** |
| French (fr) | 100 | **82.0%** | **86.0%** |
| English (en) | 100 | **75.0%** | **78.0%** |
| Italian (it) | 100 | **72.0%** | **80.0%** |
| Polish (pl) | 100 | **71.0%** | **78.0%** |
| Spanish (es) | 100 | **68.0%** | **76.0%** |
| German (de) | 100 | **64.0%** | **65.0%** |
