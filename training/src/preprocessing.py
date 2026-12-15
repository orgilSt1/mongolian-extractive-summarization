"""
Mongolian Cyrillic Sentence Segmentation, Text Cleaning, and Lexical Normalization.
Strictly separates:
  1. Lexical normalization (tokenization, stopword removal, safe multi-letter suffix stripping)
     used ONLY for TF-IDF, TextRank, and LexRank.
  2. Natural raw Cyrillic sentences (preserving case, punctuation, and morphology)
     passed directly to pretrained Mongolian BERT and Mongolian SBERT.
"""

import re
from typing import List, Tuple

WORD_TOKEN_RE = re.compile(r"[А-ЯЁӨҮа-яёөүA-Za-z0-9]+")

# Mongolian function words, particles, and auxiliary verbs
MONGOLIAN_STOPWORDS = {
    "нь", "бол", "ба", "болон", "бөгөөд", "юм", "байна", "байсан", "байгаа",
    "тухай", "дээр", "доор", "дотор", "гадна", "хувьд", "талаар", "дагуу",
    "улмаас", "хүртэл", "хойш", "өмнө", "дараа", "үед", "үеэр", "хамт",
    "энэ", "тэр", "эдгээр", "тэдгээр", "ийм", "тийм", "ямар", "хэн", "юу",
    "бид", "та", "тэд", "би", "чи", "өөрийн", "манай", "танай", "тус",
    "мөн", "л", "ч", "шүү", "даа", "дээ", "доо", "дөө", "биш", "бус",
    "гэж", "гэдэг", "гэсэн", "хэмээн", "болох", "болсон", "байх", "хийнэ",
}

# Safe multi-character Mongolian inflectional suffixes (excludes single-letter 'д'/'т'
# which would corrupt root words like 'баримт' -> 'барим' or 'амжилт' -> 'амжил')
SAFE_CYRILLIC_SUFFIXES = (
    "уудын", "үүдийн", "ийнхэн", "ийн", "ын", "ийг", "ыг",
    "аас", "ээс", "оос", "өөс", "тай", "тэй", "той",
    "ууд", "үүд", "аар", "ээр", "оор", "өөр",
)

MONGOLIAN_ABBREV_END_RE = re.compile(
    r"(?:^|[\s(«\"“])(?:[А-ЯЁӨҮ]{1,2}|ХК|ТӨХК|ХХК|УИХ|АНУ|ОХУ|БНХАУ|НҮБ|"
    r"ам|мян|сая|тэрбум|төг|км|мкв|га|л|кг|гр|орчим|онд|оны|сар|өдөр|цаг|мин|сек|"
    r"доктор|проф|др|дэд|г\.м|ташрамд|тухайлбал)\.$"
)
LOWERCASE_START_RE = re.compile(r"^[а-яёөү]")


def tokenize_raw_cyrillic(text: str) -> List[str]:
    """Tokenizes text into lowercase words without removing stopwords or stripping suffixes (used for primary ROUGE)."""
    return [t.lower() for t in WORD_TOKEN_RE.findall(text)]


def tokenize_normalized_mn(text: str, remove_stopwords: bool = True, strip_suffixes: bool = True) -> List[str]:
    """Tokenizes Mongolian text with stopword filtering and safe inflectional suffix normalization."""
    tokens = [t.lower() for t in WORD_TOKEN_RE.findall(text)]
    result: List[str] = []
    for tok in tokens:
        if len(tok) < 2:
            continue
        if remove_stopwords and tok in MONGOLIAN_STOPWORDS:
            continue
        if strip_suffixes:
            for sfx in SAFE_CYRILLIC_SUFFIXES:
                # Require at least 4 characters remaining in the stem to prevent root corruption
                if len(tok) >= len(sfx) + 4 and tok.endswith(sfx):
                    tok = tok[: -len(sfx)]
                    break
        result.append(tok)
    return result


def fix_glued_spacing(text: str) -> Tuple[str, int]:
    """Fixes missing spaces where HTML inline tags were stripped without separator."""
    fixes = 0
    text = text.replace("\xa0", " ").replace("\u200b", "")
    new_text, n1 = re.subn(r"([а-яёөү])([А-ЯЁӨҮ])", r"\1 \2", text)
    fixes += n1
    new_text, n2 = re.subn(r"([!?])([А-ЯЁӨҮа-яёөү])", r"\1 \2", new_text)
    fixes += n2
    return re.sub(r"\s+", " ", new_text).strip(), fixes


def merge_broken_sentences(sentences: List[str]) -> Tuple[List[str], int]:
    """Re-merges sentences split on Mongolian person initials, abbreviations, or mid-quote ellipses."""
    if not sentences:
        return [], 0
    merged: List[str] = []
    merge_count = 0
    i = 0
    n = len(sentences)
    while i < n:
        curr = sentences[i].strip()
        if not curr:
            i += 1
            continue
        while i + 1 < n:
            nxt = sentences[i + 1].strip()
            if not nxt:
                i += 1
                continue
            if MONGOLIAN_ABBREV_END_RE.search(curr) or LOWERCASE_START_RE.match(nxt):
                curr = f"{curr} {nxt}"
                merge_count += 1
                i += 1
            else:
                break
        merged.append(curr)
        i += 1
    return merged, merge_count
