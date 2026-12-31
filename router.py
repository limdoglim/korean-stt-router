"""Korean short-clip ASR routing. All inference is provided by the caller."""
import re

import numpy as np


MODES = {
    "whisper": ("whisper",),
    "whisper_vad": ("whisper",),
    "cohere": ("cohere",),
    "cohere_vad": ("cohere",),
    "select": ("cohere", "whisper", "team"),
}
FLAGS = {"quantity", "name", "mixed"}
NUMBER = re.compile(
    r"\d|[일이삼사오육칠팔구십백천만영공한두세네다섯여섯곱덟아홉열]+\s*"
    r"(?:원|명|분|호|번|층|개|시|킬로|미터|초|점|대|장|년|월|일|킬로그램|달러)"
)
ENGLISH = re.compile("[a-zA-Z]")
ORDINARY = re.compile(r"(?<![영공일이삼사오육칠팔구십백천만0-9])이번(?=\s|$|[은에의도])")


def has_quantity(text):
    # Exclude the common determiner 이번 but preserve numbers like 십이번.
    return bool(NUMBER.search(ORDINARY.sub(" ", text)))


def vad(x):
    """Return (speech detected, frame votes) without trimming any audio."""
    if len(x) < 400:
        return False, 0
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    spectra = np.abs(np.fft.rfft(frames * np.hanning(400), axis=1))[:, 3:101]
    mass = np.sum(spectra, axis=1) + 1e-10
    p = spectra / mass[:, None]
    flatness = np.exp(np.log(spectra + 1e-10).mean(axis=1)) / (mass / 98)
    good = (
        (np.sqrt((frames**2).mean(axis=1)) > 0.0012)
        & (flatness < 0.59)
        & (p.max(axis=1) < 0.6)
        & (mass > 1.0)
    )
    movement = np.abs(p[1:] - p[:-1]).sum(axis=1)
    votes = int(np.count_nonzero(good[1:] & good[:-1] & (movement > 0.12)))
    return votes >= 4, votes


def lexical(text):
    return any(c.isalnum() for c in text)


def policy(mode, x, hints, infer):
    """Process a single mono 16 kHz clip. Only model key and samples reach infer."""
    if mode not in MODES or type(hints) is not dict or any(
        type(value) is not bool or key not in FLAGS for key, value in hints.items()
    ):
        raise ValueError("invalid_route_flags")
    if x.ndim != 1 or len(x) > 29 * 16000 or not np.isfinite(x).all():
        raise ValueError("invalid_samples")
    active, votes = vad(x) if mode.endswith("_vad") or mode == "select" else (None, None)
    out = dict(text="", selected=None, candidates={}, reasons=[], review=[],
               errors={}, vad=active, votes=votes, calls=[])
    reasons, review = out["reasons"], out["review"]
    if not len(x) or active is False:
        reasons.append("empty_pcm" if not len(x) else "vad_suppressed")
        if any(hints.values()):
            review.append("expected_speech")
        return out

    def call(model):
        if model in out["calls"] or len(out["calls"]) >= 2:
            raise RuntimeError("call_budget_exceeded")
        out["calls"].append(model)
        try:
            text = infer(model, x)
            if not isinstance(text, str) or len(text) > 8192:
                raise ValueError("bad_response")
            text = text.strip()
            out["candidates"][model] = text
            return text
        except Exception as exc:
            out["errors"][model] = type(exc).__name__
            review.append("model_failed")
            return ""

    first = MODES[mode][0]
    primary = call(first)
    out.update(text=primary, selected=first if primary else None)
    if mode != "select":
        return out

    qty = hints.get("quantity") or has_quantity(primary)
    name = hints.get("name", False)
    mixed = hints.get("mixed") or bool(ENGLISH.search(primary))
    empty = not lexical(primary)
    triggers = [("no_primary", empty), ("quantity", qty), ("name", name), ("mixed", mixed)]
    reasons.extend(key for key, triggered in triggers if triggered)
    if not reasons:
        return out

    second = "whisper" if empty or qty or name else "team"
    alt = call(second)
    if not primary:
        review.append("empty_primary")
        if lexical(alt):
            out.update(text=alt, selected=second)
            reasons.append("vad_positive_recovery")
    elif empty:
        review.append("no_lexical_content")
    if not lexical(alt):
        review.append("empty_second")
    # Signs, decimal points and letter case may carry meaning.
    if primary != alt:
        review.append("disagreement")
        if qty or has_quantity(alt):
            review.append("check_number_unit")
        if name:
            review.append("check_name")
    if mixed or ENGLISH.search(alt):
        review.append("check_english_spelling")
    return out
