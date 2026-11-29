"""Optional automatic web glossary & title lookup (AniList GraphQL + Wikipedia JP->EN).

Runs once per new/unknown Japanese series (when `glossary.web_lookup: true` and no local
series glossary YAML matched), caches the result permanently in `data/glossaries/web_cache/`,
and gracefully no-ops when offline or for unlisted web novels.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import requests
import yaml

from .glossary import Glossary, GlossaryTerm
from .textutil import has_japanese, similarity

log = logging.getLogger("jlt.web_glossary")

ANILIST_URL = "https://graphql.anilist.co"
JA_WIKI_API = "https://ja.wikipedia.org/w/api.php"
_HEADERS = {"User-Agent": "JLT-LocalTranslator/2.0 (local-first JP-EN literary pipeline)"}

_ANILIST_QUERY = """
query ($search: String) {
  Page(perPage: 6) {
    media(search: $search, sort: SEARCH_MATCH) {
      id
      type
      format
      title { romaji english native }
      characters(sort: [ROLE, FAVOURITES_DESC], perPage: 40) {
        nodes {
          name { full native alternative }
          gender
        }
      }
    }
  }
}
"""

_VOL_TAIL_RE = re.compile(
    r"[\s\u3000]*[\(（\[【]?(?:上|中|下|前編|後編|完結|番外編|外伝|短編集|"
    r"(?:第?\s*[0-9０-９一二三四五六七八九十]+\s*[巻部編話])|"
    r"(?:vol\.?|volume|book|part)\s*\d+|\d{1,3})[\)）\]】]?[\s\u3000]*$",
    re.I,
)
_LEAD_IDX_RE = re.compile(r"^(?:[\[\(【][^\]\)】]{1,24}[\]\)】]\s*|\d{1,3}[\s_\-.]+)")
_NORM_STRIP_RE = re.compile(r"[\s\u3000_\-‐–—()（）\[\]【】『』「」《》～~・:：!?！？.,。、]+")
_KANJI_KANA_SPLIT_RE = re.compile(r"^([\u4e00-\u9fff々ヶ]{2,6})([\u3041-\u3096\u30a1-\u30f6ー]{2,8})$")


def clean_series_queries(title: str, project_name: str = "") -> list[str]:
    """Derive clean Japanese series search queries from a book title & filename (stripping volume markers)."""
    queries: list[str] = []
    for raw in (title, project_name):
        s = unicodedata.normalize("NFKC", (raw or "").replace("_", " ")).strip()
        if not s or not has_japanese(s):
            continue
        s = _LEAD_IDX_RE.sub("", s).strip()
        # Strip volume / 上下 markers iteratively (e.g. "01 化物語 （上）" -> "化物語")
        for _ in range(3):
            s2 = _VOL_TAIL_RE.sub("", s).strip()
            if s2 == s:
                break
            s = s2
        if len(s) >= 2 and s not in queries:
            queries.append(s)
        # Also try main title before subtitle delimiters (～, ―, :, -)
        main = re.split(r"[～~―—:：]", s, maxsplit=1)[0].strip()
        if len(main) >= 2 and main not in queries:
            queries.append(main)
    return queries


def _norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = _VOL_TAIL_RE.sub("", s)
    return _NORM_STRIP_RE.sub("", s).lower()


def _titles_match(query: str, native_title: str) -> bool:
    q = _norm_key(query)
    n = _norm_key(native_title)
    if not q or not n:
        return False
    if q == n:
        return True
    # Allow matching a series main title against "MainTitle ～Subtitle～" or "MainTitle: Subtitle"
    raw_n = unicodedata.normalize("NFKC", native_title or "").strip()
    raw_q = unicodedata.normalize("NFKC", query or "").strip()
    n_main = _norm_key(re.split(r"[～~―—:：\(（]", raw_n, maxsplit=1)[0])
    q_main = _norm_key(re.split(r"[～~―—:：\(（]", raw_q, maxsplit=1)[0])
    if len(q_main) >= 2 and q_main == n_main:
        return True
    short, long = (q, n) if len(q) <= len(n) else (n, q)
    return len(short) >= 3 and short in long and (len(short) / max(1, len(long))) >= 0.72


def _split_character_entries(
    jp_native: str,
    en_full: str,
    *,
    gender: str = "unknown",
    name_order: str = "western",
    ruby_readings: dict[str, str] | None = None,
) -> list[GlossaryTerm]:
    """Build full-name AND surname/given-name GlossaryTerms from an AniList character entry."""
    jp_raw = unicodedata.normalize("NFKC", (jp_native or "")).strip()
    en_clean = " ".join((en_full or "").split()).strip()
    if not jp_raw or not en_clean or not has_japanese(jp_raw) or has_japanese(en_clean):
        return []
    # Strip trailing parenthetical notes from AniList names like "Name (Child)"
    en_clean = re.sub(r"\s*\([^)]*\)\s*$", "", en_clean).strip()
    if not en_clean:
        return []

    en_words = en_clean.split()
    if name_order == "japanese" and len(en_words) == 2:
        display_full = f"{en_words[1]} {en_words[0]}"
    else:
        display_full = en_clean

    jp_compact = re.sub(r"[\s\u3000]+", "", jp_raw)
    out: list[GlossaryTerm] = []
    if len(jp_compact) >= 2:
        out.append(
            GlossaryTerm(
                jp=jp_compact,
                en=display_full,
                kind="person",
                gender=gender,
                notes="official character name (AniList)",
                source="web:anilist",
                locked=True,
            )
        )

    # Also extract family/given name parts (only >=2 Japanese chars to prevent 1-kanji substring collisions!).
    if len(en_words) == 2:
        en_given, en_family = en_words[0], en_words[1]
        jp_parts = [p for p in re.split(r"[\s\u3000・=＝]+", jp_raw) if p]
        jp_fam, jp_giv = "", ""

        if len(jp_parts) == 2:
            # Japanese names are Family Given; Western katakana names (e.g. ロキシー・ミグルディア, ヴェルドラ=テンペスト) are Given Family.
            if any(sep in jp_raw for sep in ("・", "=", "＝")) and all("\u30a0" <= ch <= "\u30ff" or ch == "ー" for ch in jp_parts[0]):
                jp_giv, jp_fam = jp_parts[0], jp_parts[1]
            else:
                jp_fam, jp_giv = jp_parts[0], jp_parts[1]
        elif len(jp_parts) == 1:
            # No space in AniList native (e.g. 戦場ヶ原ひたぎ, 忍野メメ, 羽川翼, 阿良々木暦).
            m = _KANJI_KANA_SPLIT_RE.match(jp_compact)
            if m:
                jp_fam, jp_giv = m.group(1), m.group(2)
            elif len(jp_compact) >= 3:
                # Try matching surname prefix against `en_family` using EPUB ruby or pykakasi!
                from . import jp_dict

                best_split = 0
                best_sim = 0.0
                for k in range(2, len(jp_compact)):
                    pref = jp_compact[:k]
                    _rd, hep, _src = jp_dict.lookup_reading(pref, ruby_readings=ruby_readings)
                    if not hep:
                        hep = jp_dict.kana_to_hepburn(pref)
                    if hep:
                        sc = similarity(hep, en_family)
                        if sc > best_sim:
                            best_sim = sc
                            best_split = k
                if best_split and best_sim >= 0.72:
                    jp_fam, jp_giv = jp_compact[:best_split], jp_compact[best_split:]

        if len(jp_fam) >= 2 and jp_fam != jp_compact:
            out.append(
                GlossaryTerm(
                    jp=jp_fam,
                    en=en_family,
                    kind="person",
                    gender=gender,
                    notes=f"{display_full}'s family name (AniList)",
                    source="web:anilist",
                    locked=True,
                )
            )
        if len(jp_giv) >= 2 and jp_giv != jp_compact:
            out.append(
                GlossaryTerm(
                    jp=jp_giv,
                    en=en_given,
                    kind="person",
                    gender=gender,
                    notes=f"{display_full}'s given name (AniList)",
                    source="web:anilist",
                    locked=True,
                )
            )
    return out


def _query_anilist(
    queries: list[str],
    *,
    name_order: str = "western",
    ruby_readings: dict[str, str] | None = None,
    timeout_s: float = 8.0,
) -> tuple[str | None, list[GlossaryTerm]]:
    """Query AniList GraphQL API for an official English title and character cast."""
    format_rank = {"NOVEL": 3, "MANGA": 2, "ONE_SHOT": 2, "TV": 1, "MOVIE": 1, "OVA": 1}
    best_media: dict[str, Any] | None = None
    best_score = -1

    for q in queries:
        try:
            resp = requests.post(
                ANILIST_URL,
                json={"query": _ANILIST_QUERY, "variables": {"search": q}},
                headers=_HEADERS,
                timeout=timeout_s,
            )
            if resp.status_code != 200:
                continue
            media_list = (resp.json().get("data") or {}).get("Page", {}).get("media") or []
        except Exception as exc:
            log.debug("AniList lookup failed for '%s': %s", q, exc)
            return None, []

        for m in media_list:
            native = ((m.get("title") or {}).get("native") or "").strip()
            if not _titles_match(q, native):
                continue
            nodes = ((m.get("characters") or {}).get("nodes") or [])
            score = format_rank.get(str(m.get("format") or ""), 0) * 100 + len(nodes)
            if score > best_score:
                best_score = score
                best_media = m
        if best_media is not None:
            break

    if not best_media:
        return None, []

    t_obj = best_media.get("title") or {}
    title_en = (t_obj.get("english") or t_obj.get("romaji") or "").strip()
    if not title_en or has_japanese(title_en):
        title_en = None

    terms: list[GlossaryTerm] = []
    seen_jp: set[str] = set()
    # Add series title itself if native is Japanese and distinct
    native_title = (t_obj.get("native") or "").strip()
    if native_title and title_en and len(native_title) >= 2:
        terms.append(
            GlossaryTerm(
                jp=native_title,
                en=title_en,
                kind="title",
                notes="official series title (AniList)",
                source="web:anilist",
                locked=True,
            )
        )
        seen_jp.add(native_title)

    for node in ((best_media.get("characters") or {}).get("nodes") or []):
        n_obj = node.get("name") or {}
        jp_n = (n_obj.get("native") or "").strip()
        en_n = (n_obj.get("full") or "").strip()
        raw_g = str(node.get("gender") or "").strip().lower()
        gender = "male" if raw_g == "male" else ("female" if raw_g == "female" else "unknown")
        for term in _split_character_entries(jp_n, en_n, gender=gender, name_order=name_order, ruby_readings=ruby_readings):
            if term.jp not in seen_jp:
                terms.append(term)
                seen_jp.add(term.jp)
    return title_en, terms


def _query_wikipedia_title(queries: list[str], *, timeout_s: float = 8.0) -> str | None:
    """Look up the official English title of a Japanese book via ja.wikipedia.org interlanguage links."""
    for q in queries:
        try:
            r = requests.get(
                JA_WIKI_API,
                params={"action": "query", "format": "json", "list": "search", "srsearch": q, "srlimit": 3},
                headers=_HEADERS,
                timeout=timeout_s,
            )
            if r.status_code != 200:
                continue
            hits = (r.json().get("query") or {}).get("search") or []
            matched_ja = next((h["title"] for h in hits if _titles_match(q, h.get("title", ""))), None)
            if not matched_ja:
                continue
            r2 = requests.get(
                JA_WIKI_API,
                params={"action": "query", "format": "json", "titles": matched_ja, "prop": "langlinks", "lllang": "en"},
                headers=_HEADERS,
                timeout=timeout_s,
            )
            if r2.status_code != 200:
                continue
            for pg in ((r2.json().get("query") or {}).get("pages") or {}).values():
                lls = pg.get("langlinks") or []
                if lls:
                    en_title = str(lls[0].get("*") or "").strip()
                    # Strip Wikipedia disambiguation suffix like "(novel)" or "(light novel)"
                    en_title = re.sub(r"\s*\([^)]*(?:novel|manga|book|series|film|anime)[^)]*\)\s*$", "", en_title, flags=re.I).strip()
                    if en_title and not has_japanese(en_title):
                        return en_title
        except Exception as exc:
            log.debug("Wikipedia lookup failed for '%s': %s", q, exc)
            return None
    return None


def _cache_slug(query: str) -> str:
    slug = re.sub(r"[^\w\-]+", "_", query.strip(), flags=re.U).strip("_").lower()
    return (slug or "series")[:60]


def fetch_web_glossary(
    *,
    title: str,
    project_name: str = "",
    cache_dir: Path,
    name_order: str = "western",
    ruby_readings: dict[str, str] | None = None,
    timeout_s: float = 8.0,
) -> tuple[Path | None, str | None, int]:
    """Fetch & cache official English title + character cast from AniList / Wikipedia JP->EN.

    Returns `(cache_yaml_path_or_None, official_title_en_or_None, num_terms)`.
    Always safe when offline or when a title is not indexed.
    """
    queries = clean_series_queries(title, project_name)
    if not queries:
        return None, None, 0

    cache_dir.mkdir(parents=True, exist_ok=True)
    # 1. Check local cache first (zero network call on subsequent runs or sequels in the same series!)
    for q in queries:
        cpath = cache_dir / f"{_cache_slug(q)}.yaml"
        if cpath.exists():
            try:
                raw = yaml.safe_load(cpath.read_text(encoding="utf-8")) or {}
                cached_title = str(raw.get("title_en") or "").strip() or None
                gl = Glossary.load_yaml(cpath, force_locked=True)
                return (cpath if len(gl) > 0 else None), cached_title, len(gl)
            except Exception:
                pass

    # 2. Query AniList GraphQL (light novels, manga, anime, VNs)
    title_en, terms = _query_anilist(
        queries,
        name_order=name_order,
        ruby_readings=ruby_readings,
        timeout_s=timeout_s,
    )

    # 3. Query Wikipedia JP->EN for classic novels / non-anime books or missing English title
    if not title_en:
        title_en = _query_wikipedia_title(queries, timeout_s=timeout_s)

    if not terms and not title_en:
        return None, None, 0

    cpath = cache_dir / f"{_cache_slug(queries[0])}.yaml"
    header = (
        f"# Auto-fetched web glossary cache for: {queries[0]}\n"
        "# Source: AniList GraphQL / Wikipedia JP->EN. Edit freely or set `locked: false` to override.\n\n"
    )
    payload: dict[str, Any] = {
        "source_query": queries[0],
        "title_en": title_en or "",
        "terms": [t.to_yaml_dict() for t in terms],
    }
    cpath.write_text(
        header + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=120),
        encoding="utf-8",
    )
    return (cpath if terms else None), title_en, len(terms)
