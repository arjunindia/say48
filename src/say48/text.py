"""Split text into sentences for per-sentence TTS inference.

Handles common abbreviations (Mr., Dr., e.g., ...), decimals (3.14), ellipses,
quotes after the final mark, and CJK enders. Tiny fragments are merged into the
previous sentence.
"""

_ENDERS = ".!?…。！？"
_CJK_ENDERS = "…。！？"
_CLOSERS = "\"')]”’」』"
_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
    "u.s", "a.m", "p.m", "no", "nos", "fig", "figs", "approx", "dept", "est",
    "inc", "ltd", "co", "mt", "ft", "esp", "min", "max", "vol", "sect",
}


def split_sentences(text: str, min_chars: int = 8) -> list[str]:
    text = " ".join(str(text).split())
    if not text:
        return []

    out, start, i, n = [], 0, 0, len(text)
    while i < n:
        c = text[i]
        if c in _ENDERS:
            # keep decimals and version numbers together
            if c == "." and 0 < i < n - 1 and text[i - 1].isdigit() and text[i + 1].isdigit():
                i += 1
                continue
            j = i
            has_cjk_ender = False
            while j < n and (text[j] in _ENDERS or text[j] in _CLOSERS):
                if text[j] in _CJK_ENDERS:
                    has_cjk_ender = True
                j += 1
            if j < n and not text[j].isspace():
                # CJK sentence punctuation ends sentences without a following space.
                if not has_cjk_ender:
                    i = j
                    continue
            before = text[start:i].split()
            last = before[-1].lower().strip("\"'()[]") if before else ""
            if last in _ABBREV or (len(last) == 1 and last.isalpha()):
                i = j
                continue
            sentence = text[start:j].strip()
            if sentence:
                out.append(sentence)
            start = i = j
            continue
        i += 1

    tail = text[start:].strip()
    if tail:
        out.append(tail)

    merged = []
    for s in out:
        if merged and len(s) < min_chars:
            merged[-1] = f"{merged[-1]} {s}"
        else:
            merged.append(s)
    return merged
