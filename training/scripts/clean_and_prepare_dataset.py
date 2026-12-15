#!/usr/bin/env python3
"""
Dataset Cleaning, Sentence Repair & Pilot Split Generator for Ikon.mn Dataset.
Preserves raw ikon_dataset.json untouched and outputs:
  1. ikon_dataset_cleaned.json (full cleaned dataset for extractive summarization)
  2. ikon_pilot_30.json (stratified 30-article pilot subset for fast pipeline testing)
  3. cleaning_audit_summary.json (detailed before/after statistics & logged empty/excluded articles)
"""

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Common Mongolian abbreviations and initials that should NOT trigger sentence splits
MONGOLIAN_ABBREV_END_RE = re.compile(
    r"(?:^|[\s(«\"“])(?:[А-ЯЁӨҮ]{1,2}|ХК|ТӨХК|ХХК|УИХ|АНУ|ОХУ|БНХАУ|НҮБ|"
    r"ам|мян|сая|тэрбум|төг|км|мкв|га|л|кг|гр|орчим|онд|оны|сар|өдөр|цаг|мин|сек|"
    r"доктор|проф|др|дэд|г\.м|ташрамд|тухайлбал)\.$"
)
LOWERCASE_START_RE = re.compile(r"^[а-яёөү]")
GLUED_CYRILLIC_RE = re.compile(r"([а-яёөү])([А-ЯЁӨҮ][а-яёөү])")
GLUED_ASCII_CYRILLIC_RE = re.compile(
    r"([а-яёөү]{2,})([A-Za-z0-9]{2,})|([A-Za-z0-9]{2,})([а-яёөү]{2,})"
)


def fix_glued_spacing(text: str) -> Tuple[str, int]:
    """Inserts missing space where p.get_text(strip=True) glued HTML inline elements."""
    fixes = 0
    # Normalize non-breaking spaces and multiple spaces
    text = text.replace("\xa0", " ").replace("\u200b", "")

    # Case 1: lowercase Cyrillic immediately followed by Uppercase+lowercase Cyrillic
    # e.g., "сэдвээрХЭҮК-ын" or "доктор Г.Нарантуяаилтгэл"
    new_text, n1 = re.subn(r"([а-яёөү])([А-ЯЁӨҮ])", r"\1 \2", text)
    fixes += n1
    text = new_text

    # Ensure space after sentence punctuation if followed directly by a Cyrillic word
    # (excluding initials like У.Хүрэлсүх which are single capital letter + dot + Capital)
    new_text, n2 = re.subn(r"([!?])([А-ЯЁӨҮа-яёөү])", r"\1 \2", text)
    fixes += n2
    text = new_text

    text = re.sub(r"\s+", " ", text).strip()
    return text, fixes


def merge_broken_sentences(sentences: List[str]) -> Tuple[List[str], int]:
    """Merges sentences wrongly split at Mongolian initials, abbreviations, or mid-sentence ellipses."""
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

            # Rule 1: Current ends with Mongolian initial/abbreviation (e.g., "Ц.", "проф.")
            is_abbrev_split = bool(MONGOLIAN_ABBREV_END_RE.search(curr))
            # Rule 2: Next starts with lowercase Cyrillic letter (e.g. after "..." or abbreviation)
            is_lower_continuation = bool(LOWERCASE_START_RE.match(nxt))

            if is_abbrev_split or is_lower_continuation:
                curr = f"{curr} {nxt}"
                merge_count += 1
                i += 1
            else:
                break

        merged.append(curr)
        i += 1

    return merged, merge_count


def is_valid_sentence(sent: str, title: str) -> bool:
    """Filters out exact title duplicates, pure numbers/percentages, and emoji-only noise."""
    s = sent.strip()
    if not s:
        return False
    if title and s == title.strip():
        return False
    # Must contain at least one Cyrillic letter
    if not re.search(r"[А-ЯЁӨҮа-яёөү]", s):
        return False
    # Filter isolated 1-word table headers or fragments shorter than 8 chars unless ending with ! or ?
    if len(s) < 8 and not s.endswith(("!", "?")):
        return False
    return True


def clean_dataset(
    raw_path: Path,
    cleaned_out_path: Path,
    pilot_out_path: Path,
    report_out_path: Path,
    min_sentences: int = 3,
) -> Dict[str, Any]:
    with open(raw_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    cleaned_articles: List[Dict[str, Any]] = []
    excluded_articles: List[Dict[str, Any]] = []
    seen_url_or_content = set()

    stats = {
        "raw_articles": len(raw_data),
        "raw_sentences": 0,
        "spacing_fixes_applied": 0,
        "broken_sentences_merged": 0,
        "title_duplicates_removed": 0,
        "internal_duplicate_sentences_removed": 0,
        "short_noise_fragments_removed": 0,
        "empty_raw_articles": 0,
        "excluded_too_short_or_duplicate_articles": 0,
        "cleaned_articles": 0,
        "cleaned_sentences": 0,
    }

    for idx, item in enumerate(raw_data):
        title = str(item.get("Title", "")).strip()
        url = str(item.get("url", "")).strip()
        cat = str(item.get("type", "unknown")).strip()
        raw_sents = [s.strip() for s in item.get("txt", []) if isinstance(s, str) and s.strip()]
        stats["raw_sentences"] += len(raw_sents)

        if len(raw_sents) == 0:
            stats["empty_raw_articles"] += 1
            excluded_articles.append(
                {"index": idx, "reason": "empty_raw_txt", "Title": title, "type": cat, "url": url}
            )
            continue

        # Step 1: Fix glued words from HTML p.get_text(strip=True)
        spaced_sents = []
        for s in raw_sents:
            fixed_s, n_fix = fix_glued_spacing(s)
            stats["spacing_fixes_applied"] += n_fix
            spaced_sents.append(fixed_s)

        # Step 2: Merge broken sentences (initials, abbreviations, lowercase continuations)
        merged_sents, n_merged = merge_broken_sentences(spaced_sents)
        stats["broken_sentences_merged"] += n_merged

        # Step 3: Remove exact title duplicates, noise fragments, and internal duplicate sentences
        final_sents: List[str] = []
        seen_sents = set()
        for s in merged_sents:
            if title and s == title:
                stats["title_duplicates_removed"] += 1
                continue
            if not is_valid_sentence(s, title):
                stats["short_noise_fragments_removed"] += 1
                continue
            if s in seen_sents:
                stats["internal_duplicate_sentences_removed"] += 1
                continue
            seen_sents.add(s)
            final_sents.append(s)

        # Step 4: Check article-level exact content duplication (e.g., reposted promo articles)
        content_fingerprint = (title, tuple(final_sents[:5]))
        if content_fingerprint in seen_url_or_content:
            stats["excluded_too_short_or_duplicate_articles"] += 1
            excluded_articles.append(
                {"index": idx, "reason": "duplicate_article_content", "Title": title, "type": cat, "url": url}
            )
            continue

        if len(final_sents) < min_sentences:
            stats["excluded_too_short_or_duplicate_articles"] += 1
            excluded_articles.append(
                {
                    "index": idx,
                    "reason": f"fewer_than_{min_sentences}_valid_sentences ({len(final_sents)})",
                    "Title": title,
                    "type": cat,
                    "url": url,
                }
            )
            continue

        seen_url_or_content.add(content_fingerprint)
        cleaned_item = dict(item)
        cleaned_item["article_id"] = idx
        cleaned_item["txt"] = final_sents
        cleaned_item["num_sentences"] = len(final_sents)
        cleaned_articles.append(cleaned_item)
        stats["cleaned_sentences"] += len(final_sents)

    stats["cleaned_articles"] = len(cleaned_articles)
    stats["cleaned_avg_sentences"] = round(
        stats["cleaned_sentences"] / max(len(cleaned_articles), 1), 2
    )

    # Create stratified 30-article pilot dataset (1-2 articles per category with 8-35 sentences)
    by_cat = collections.defaultdict(list)
    for art in cleaned_articles:
        if 8 <= art["num_sentences"] <= 35:
            by_cat[art["type"]].append(art)

    pilot_articles: List[Dict[str, Any]] = []
    categories = sorted(by_cat.keys())
    # Round-robin selection across categories up to 30 articles
    round_idx = 0
    while len(pilot_articles) < 30:
        added_in_round = False
        for cat in categories:
            if round_idx < len(by_cat[cat]) and len(pilot_articles) < 30:
                pilot_articles.append(by_cat[cat][round_idx])
                added_in_round = True
        if not added_in_round:
            break
        round_idx += 1

    cleaned_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cleaned_out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cleaned_articles, f, ensure_ascii=False, indent=2)

    with open(pilot_out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(pilot_articles, f, ensure_ascii=False, indent=2)

    report_data = {
        "statistics": stats,
        "pilot_set_count": len(pilot_articles),
        "pilot_categories": dict(collections.Counter(a["type"] for a in pilot_articles)),
        "excluded_articles_count": len(excluded_articles),
        "excluded_articles": excluded_articles,
    }
    with open(report_out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    return report_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean ikon_dataset.json and build 30-article pilot set.")
    parser.add_argument("--input", type=str, default="ikon_dataset.json", help="Input raw JSON path")
    parser.add_argument("--output", type=str, default="ikon_dataset_cleaned.json", help="Output cleaned JSON path")
    parser.add_argument("--pilot", type=str, default="ikon_pilot_30.json", help="Output 30-article pilot JSON path")
    parser.add_argument("--report", type=str, default="cleaning_audit_summary.json", help="Output cleaning audit JSON")
    args = parser.parse_args()

    summary = clean_dataset(
        Path(args.input),
        Path(args.output),
        Path(args.pilot),
        Path(args.report),
    )
    print(json.dumps(summary["statistics"], indent=2, ensure_ascii=False))
    print(f"Pilot set saved ({summary['pilot_set_count']} articles across {len(summary['pilot_categories'])} categories).")


if __name__ == "__main__":
    main()
