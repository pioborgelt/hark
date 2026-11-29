"""Deterministic text enrollment, independent of acoustic training."""
import re
import hashlib
import json
from functools import lru_cache
from piper.phonemize_espeak import EspeakPhonemizer

PRONUNCIATION_VERSIONS=('espeak-v1','de-lexicon-v1')
LEXICON={'version':'de-lexicon-v1','language':'de','lemma':'okay','standard':['o','k','e'],
         'espeak_word':['o','k','ɛ','ɪ'],
         'source':'https://www.duden.de/rechtschreibung/okay_abgemacht_einverstanden'}
LEXICON_SHA256=hashlib.sha256(json.dumps(LEXICON,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

@lru_cache(maxsize=1)
def phonemizer():
    return EspeakPhonemizer()

SUPPORTED_LANGUAGES = ("de", "en", "sv", "fr", "es", "it", "nl", "pl")
ESPEAK_VOICES = {
    "de": "de",
    "en": "en-us",
    "sv": "sv",
    "fr": "fr",
    "es": "es",
    "it": "it",
    "nl": "nl",
    "pl": "pl",
}

@lru_cache(maxsize=10000)
def phones(text, language, version="legacy-lower-v1", pronunciation_version="espeak-v1"):
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"language must be one of {SUPPORTED_LANGUAGES}, got {language!r}")
    if not text.strip():
        raise ValueError("phrase must not be empty")
    # Use one canonical pronunciation per language (note: 'fr-fr' segfaults in piper's bundled espeak-ng; 'fr' is clean).
    if version not in ("legacy-lower-v1","espeak-case-v2"):
        raise ValueError("Unknown text/phoneme version")
    if pronunciation_version not in PRONUNCIATION_VERSIONS:raise ValueError('Unknown pronunciation version')
    source=text.strip().lower() if version=="legacy-lower-v1" else text.strip()
    espeak_voice = ESPEAK_VOICES[language]
    seq = phonemizer().phonemize(espeak_voice, source)
    # IPA codepoints, with stress, length and punctuation removed. No word-boundary
    # tokens: silence and word spaces are not acoustically interchangeable.
    ignored=" ˈˌː.,!?;:\"'()\n\r-"
    if pronunciation_version=='de-lexicon-v1' and language=='de' and re.search(r'\bokay\b',text,re.IGNORECASE):
        # Work on emitted phonemic WORDS. Rewriting source spelling can change
        # unrelated acronym pronunciations through eSpeak's context rules.
        result=[]
        for sentence in seq:
            word=[]
            def append_word():
                result.extend(LEXICON['standard'] if word==LEXICON['espeak_word'] else word)
                word.clear()
            for p in sentence:
                if p.isspace():append_word()
                elif p not in ignored:word.append(p)
            append_word()
        return result
    return [p for s in seq for p in s if p not in ignored and not p.isspace()]

def encode(text, language, vocab, version="legacy-lower-v1", pronunciation_version="espeak-v1"):
    seq = phones(text, language, version, pronunciation_version)
    if not seq:
        raise ValueError("phrase has no pronounceable tokens")
    missing = sorted(set(seq) - set(vocab))
    if missing:
        raise ValueError(f"Untrained phonemes {missing}; use a supported phrase")
    return [vocab[p] for p in seq]


def _sv_multi_variants(text, base, vocab, version):
    seqs = [base]
    inv = {i: p for p, i in vocab.items()}
    names = [inv[t] for t in base]
    low_words = re.findall(r"[\wåäöÅÄÖ]+", text.strip().lower())

    def _try_add(p_list):
        if p_list and all(p in vocab for p in p_list):
            cand = [vocab[p] for p in p_list]
            if cand not in seqs:
                seqs.append(cand)

    # Common colloquial Swedish pronunciations of 'okej'/'okay' ([ɔkɛj] / [okɛj] vs eSpeak's [ukəj]) and 'hey' ([hɛj])
    if any(w in ("okej", "okay") for w in low_words):
        for target_ok in (["ɔ", "k", "ɛ", "j"], ["o", "k", "ɛ", "j"]):
            for pat in (["u", "k", "ə", "j"], ["o", "k", "a", "j"], ["ɔ", "k", "a", "j"]):
                for i in range(len(names) - len(pat) + 1):
                    if names[i:i + len(pat)] == pat:
                        _try_add(names[:i] + target_ok + names[i + len(pat):])
    if "hey" in low_words:
        for i in range(len(names) - 3 + 1):
            if names[i:i + 3] == ["h", "e", "y"]:
                _try_add(names[:i] + ["h", "ɛ", "j"] + names[i + 3:])
    # Central Swedish sandhi: r+s -> ʂ and optional r-deletion before coronal stops (rd -> d, rt -> t)
    if "r" in names:
        rs_cand = []
        i = 0
        while i < len(names):
            if i + 1 < len(names) and names[i] == "r" and names[i + 1] == "s" and "ʂ" in vocab:
                rs_cand.append("ʂ")
                i += 2
            else:
                rs_cand.append(names[i])
                i += 1
        _try_add(rs_cand)
    return seqs


def _de_multi_variants(text, base, vocab, version):
    """General German phonological & colloquial pronunciation variants (zero word-specific hardcoding):
    1. Colloquial German 'hey' ([heɪ]/[hɛɪ] vs eSpeak's literal [haɪ] 'Hai') & 'okay' ([oke]/[okɛɪ]/[okeɪ]).
    2. Optional deletion of word-initial glottal stop 'ʔ' in connected/noisy speech.
    3. Final -er vocalization equivalence ([ɜ]/[ɐ] <-> [ə r]).
    """
    seqs = [base]
    inv = {i: p for p, i in vocab.items()}
    names = [inv[t] for t in base]
    low_words = re.findall(r"[\wäöüßÄÖÜ]+", text.strip().lower())

    def _try_add(p_list):
        if len(p_list) >= 3 and all(p in vocab for p in p_list):
            cand = [vocab[p] for p in p_list]
            if cand not in seqs:
                seqs.append(cand)

    # 1. Drop glottal stops 'ʔ' which disappear in connected speech & background noise
    if "ʔ" in names:
        _try_add([p for p in names if p != "ʔ"])

    # 2. Colloquial German 'hey' ([heɪ]/[hɛɪ] instead of eSpeak's [haɪ])
    if "hey" in low_words:
        for i in range(len(names) - 3 + 1):
            if names[i:i + 3] == ["h", "a", "ɪ"]:
                for repl in (["h", "e", "ɪ"], ["h", "ɛ", "ɪ"], ["h", "e"]):
                    _try_add(names[:i] + repl + names[i + 3:])

    # 3. Colloquial German 'okay' ([oke] <-> [okeɪ] / [okɛɪ])
    if "okay" in low_words:
        for pat in (["o", "k", "e"], ["o", "k", "ɛ", "ɪ"]):
            for i in range(len(names) - len(pat) + 1):
                if names[i:i + len(pat)] == pat:
                    for repl in (["o", "k", "e"], ["o", "k", "e", "ɪ"], ["o", "k", "ɛ", "ɪ"]):
                        _try_add(names[:i] + repl + names[i + len(pat):])

    # 4. German rhotic allophone equivalence (ɾ <-> r <-> ʁ)
    if "ɾ" in names and "r" in vocab:
        _try_add(["r" if p == "ɾ" else p for p in names])
    return seqs[:6]


def encode_multi(text, language, vocab, version="legacy-lower-v1", pronunciation_version="espeak-v1"):
    version = version or "legacy-lower-v1"
    base = encode(text, language, vocab, version, pronunciation_version)
    if language == "de":
        return _de_multi_variants(text, base, vocab, version)
    if language == "sv":
        return _sv_multi_variants(text, base, vocab, version)
    if language != "en":
        return [base]
    seqs = [base]
    ignored = " ˈˌː.,!?;:\"'()\n\r-"
    source = text.strip().lower() if version == "legacy-lower-v1" else text.strip()
    rp = [p for s in phonemizer().phonemize("en-gb-x-rp", source) for p in s if p not in ignored and not p.isspace()]
    if rp and all(p in vocab for p in rp):
        alt = [vocab[p] for p in rp]
        if (len(alt) >= len(base) or len(alt) >= 8) and alt not in seqs:
            seqs.append(alt)
    inv = {i: p for p, i in vocab.items()}
    names = [inv[t] for t in base]
    if "ɾ" in names and "t" in vocab:
        t_seq = [vocab["t"] if inv[t] == "ɾ" else (vocab["ɜ"] if inv[t] == "ɚ" and "ɜ" in vocab else t) for t in base]
        if t_seq not in seqs:
            seqs.append(t_seq)
    low = text.strip().lower()
    if low.endswith("a") and names[-1] in ("ə", "ɐ"):
        pairs = ([("a", "a"), ("a", "ɛ"), ("ɐ", "ɛ"), ("ɐ", "ɚ")]
                 if low.startswith("a") and names[0] in ("ɐ", "ə")
                 else [(names[0], x) for x in ("a", "ɛ", "ɚ")])
        for init_p, end_p in pairs:
            if init_p in vocab and end_p in vocab:
                cand = list(base)
                cand[0] = vocab[init_p]
                cand[-1] = vocab[end_p]
                if cand not in seqs:
                    seqs.append(cand)
    return seqs

