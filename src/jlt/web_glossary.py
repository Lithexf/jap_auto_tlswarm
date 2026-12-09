"""Optional, strictly budgeted online glossary discovery & official-spelling cross-check.

Design guarantees (offline-first & anti-loop):
  - Hard per-run request ceiling (`max_requests_per_run`, default 15 in `auto` mode), per-host
    request caps, per-host serial pacing, and a total wall-clock cap (`web_timeout_s`, default 20s).
  - Immediate global offline circuit breaker on the first DNS/connect failure, and immediate
    per-host circuit breaker on HTTP 429 / 403 / 503 or MediaWiki `maxlag` / `ratelimited`.
  - Versioned, atomic disk cache (`schema_version: 2`) with both positive (30d) and negative (7d)
    TTLs — including caching `"unlisted_series"` so original web novels never re-query on re-runs.
  - Zero recursive alias expansion, zero wikilink chasing, and zero katakana sub-token loops.
  - Pipe-batched MediaWiki/Wikidata queries (up to 50 titles in 1 GET) + single-call Fandom
    `generator=search&prop=revisions&rvsection=0` + series-once bulk `{{Nihongo}}` harvesting.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import re
import threading
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

import requests
import yaml

from .glossary import Glossary, GlossaryTerm
from .textutil import has_japanese, similarity

log = logging.getLogger("jlt.web_glossary")

ANILIST_URL = "https://graphql.anilist.co"
JA_WIKI_API = "https://ja.wikipedia.org/w/api.php"
EN_WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"

CACHE_SCHEMA_VERSION = 2
DEFAULT_USER_AGENT = "EnKami-JLT/2.0 (https://github.com/Lithexf/; local-first JP-EN literary pipeline) python-requests"
_HEADERS = {"User-Agent": DEFAULT_USER_AGENT}

_DEFAULT_HOST_LIMITS: dict[str, int] = {
    "graphql.anilist.co": 2,
    "ja.wikipedia.org": 4,
    "en.wikipedia.org": 4,
    "www.wikidata.org": 3,
    "__fandom__": 10,
}
_DEFAULT_HOST_INTERVAL_S: dict[str, float] = {
    "graphql.anilist.co": 0.30,
    "ja.wikipedia.org": 0.25,
    "en.wikipedia.org": 0.25,
    "www.wikidata.org": 0.25,
    "__fandom__": 0.35,
}
_WIKIMEDIA_HOSTS = {"ja.wikipedia.org", "en.wikipedia.org", "www.wikidata.org"}

_ANILIST_QUERY = """
query ($search: String) {
  Page(perPage: 6) {
    media(search: $search, sort: SEARCH_MATCH) {
      id
      type
      format
      synonyms
      title { romaji english native }
      characters(sort: [ROLE, FAVOURITES_DESC], perPage: 50) {
        nodes {
          name { full native alternative }
          gender
        }
      }
    }
  }
}
"""

_GENERIC_FANDOM_WIKIS = {
    "isekai", "anime", "manga", "fiction", "villains", "heroes", "shipping",
    "vsbattles", "powerlisting", "character-stats-and-profiles", "community",
    "en", "japanese", "literature", "books", "novel", "lightnovel", "dubbing",
    "voiceacting", "tvtropes", "fanon", "all-worlds-alliance",
}
_SKIP_WIKI_TITLE_RE = re.compile(
    r"(?:\((?:episode|chapter|anime|manga|novel|web novel|light novel)\)|"
    r"\b(?:episode\s*\d+|chapter\s*\d+|volume\s*\d+|light\s+volume\s*\d+|timeline|gallery|transcript)\b)",
    re.I,
)
_NIHONGO_RE = re.compile(r"\{\{[Nn]ihongo\|([^{}]{2,240})\}\}")
_BOLD_RE = re.compile(r"'''([^'\n]{2,80})'''")
_WIKILINK_RE = re.compile(r"\[\[(?:[^|\]]+\|)?([^\]]+)\]\]")
_REF_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/?>", re.S | re.I)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_AKA_BOLD_RE = re.compile(
    r"(?:also\s+known\s+as|officially\s+(?:translated|localized|romanized|named)\s+as|"
    r"localized\s+as|translated\s+as|known\s+in\s+(?:the\s+)?(?:english|ln|light\s+novel)\s+as)\s+"
    r"(?:'''|\"|“)([^'\"\n“”]{2,60}?)(?:'''|\"|”)",
    re.I,
)
_AKA_PLAIN_RE = re.compile(
    r"(?:also\s+known\s+as|officially\s+(?:translated|localized|romanized|named)\s+as|"
    r"localized\s+as|translated\s+as)\s+"
    r"([A-Z][A-Za-z0-9\-]*(?:\s+(?:(?:of|the|and|in|on|to|de|von|van)\s+)?[A-Z][A-Za-z0-9\-]*){0,5})",
    re.I,
)
_KATAKANA_SEQ_RE = re.compile(r"[\u30a1-\u30f6ー]{3,}")
_EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]+")
_ROMAN_SMALL_STOP = {"of", "the", "and", "in", "on", "to", "for", "a", "an", "de", "no", "wa", "ga"}

_VOL_TAIL_RE = re.compile(
    r"[\s\u3000]*[\(（\[【]?(?:上|中|下|前編|後編|完結|番外編|外伝|短編集|"
    r"(?:第?\s*[0-9０-９一二三四五六七八九十]+\s*[巻部編話])|"
    r"(?:vol\.?|volume|book|part)\s*\d+|\d{1,3})[\)）\]】]?[\s\u3000]*$",
    re.I,
)
_TRAIL_PAREN_RE = re.compile(r"[\s\u3000]*[\(（\[【][^\)）\]】]{1,28}[\)）\]】][\s\u3000]*$")
_LEAD_IDX_RE = re.compile(r"^(?:[\[\(【][^\]\)】]{1,24}[\]\)】]\s*|\d{1,3}[\s_\-.]+)")
_NORM_STRIP_RE = re.compile(r"[\s\u3000_\-‐–—()（）\[\]【】『』「」《》～~・:：!?！？.,。、]+")
_KANJI_KANA_SPLIT_RE = re.compile(r"^([\u4e00-\u9fff々ヶ]{2,6})([\u3041-\u3096\u30a1-\u30f6ー]{2,8})$")


# ──────────────────────────────────────────────────────────────────────────────
#  Injectable Transport, Budget, Rate Limiter & Circuit Breaker
# ──────────────────────────────────────────────────────────────────────────────

# Signature: transport(method, url, *, params=None, json_body=None, headers=None, timeout=(2.5, 5.0)) -> (status_code, json_or_None, headers_dict)
TransportFn = Callable[..., tuple[int, Any, dict[str, str]]]
_DEFAULT_TRANSPORT: TransportFn | None = None


def set_default_transport(transport: TransportFn | None) -> None:
    """Install or clear a process-wide HTTP transport override (used by tests to block live sockets)."""
    global _DEFAULT_TRANSPORT
    _DEFAULT_TRANSPORT = transport


def get_default_transport() -> TransportFn | None:
    return _DEFAULT_TRANSPORT


@dataclass
class WebTelemetry:
    """Structured counters for online glossary discovery & cross-checking."""

    mode: str = "auto"
    requests_by_host: dict[str, int] = field(default_factory=dict)
    total_requests: int = 0
    cache_hits_pos: int = 0
    cache_hits_neg: int = 0
    bulk_harvest_hits: int = 0
    skipped_by_reason: dict[str, int] = field(default_factory=dict)
    circuit_trips: list[str] = field(default_factory=list)
    auto_applied: int = 0
    suggested_for_review: int = 0
    elapsed_s: float = 0.0

    def record_request(self, host: str) -> None:
        self.total_requests += 1
        self.requests_by_host[host] = self.requests_by_host.get(host, 0) + 1

    def record_skip(self, reason: str, count: int = 1) -> None:
        if count > 0:
            self.skipped_by_reason[reason] = self.skipped_by_reason.get(reason, 0) + count

    def record_trip(self, reason: str) -> None:
        if reason not in self.circuit_trips:
            self.circuit_trips.append(reason)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "total_requests": self.total_requests,
            "requests_by_host": dict(self.requests_by_host),
            "cache_hits_pos": self.cache_hits_pos,
            "cache_hits_neg": self.cache_hits_neg,
            "bulk_harvest_hits": self.bulk_harvest_hits,
            "skipped_by_reason": dict(self.skipped_by_reason),
            "circuit_trips": list(self.circuit_trips),
            "auto_applied": self.auto_applied,
            "suggested_for_review": self.suggested_for_review,
            "elapsed_s": round(self.elapsed_s, 2),
        }


@dataclass
class RequestBudget:
    """Hard caps for a single pipeline run."""

    max_requests: int = 15
    host_limits: dict[str, int] = field(default_factory=lambda: dict(_DEFAULT_HOST_LIMITS))
    wall_clock_cap_s: float = 20.0
    connect_timeout_s: float = 2.5
    read_timeout_s: float = 5.0
    min_interval_by_host: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_HOST_INTERVAL_S))


class RateLimitedWebClient:
    """Single-session HTTP client with per-host serial pacing, hard budgets, and instant circuit breakers."""

    def __init__(
        self,
        *,
        budget: RequestBudget | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        telemetry: WebTelemetry | None = None,
        transport: TransportFn | None = None,
        pacing_enabled: bool = True,
    ) -> None:
        self.budget = budget or RequestBudget()
        self.user_agent = (user_agent or DEFAULT_USER_AGENT).strip()
        self.telemetry = telemetry if telemetry is not None else WebTelemetry()
        self._transport = transport if transport is not None else _DEFAULT_TRANSPORT
        self._pacing_enabled = pacing_enabled and (self._transport is None)
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"})
        self._deadline = time.monotonic() + max(1.0, float(self.budget.wall_clock_cap_s))
        self._lock = threading.Lock()
        self._host_locks: dict[str, threading.Lock] = {}
        self._host_counts: dict[str, int] = {}
        self._host_last_ts: dict[str, float] = {}
        self.total_requests = 0
        self.had_any_online_response = False
        self.global_offline = False
        self.tripped_hosts: set[str] = set()

    def close(self) -> None:
        try:
            self._session.close()
        except Exception:
            pass

    def __enter__(self) -> "RateLimitedWebClient":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @staticmethod
    def _host_bucket(host: str) -> str:
        return "__fandom__" if host.endswith(".fandom.com") else host

    def remaining_total(self) -> int:
        return max(0, self.budget.max_requests - self.total_requests)

    def remaining_for_host(self, host: str) -> int:
        bucket = self._host_bucket(host)
        cap = self.budget.host_limits.get(bucket, self.budget.host_limits.get(host, 4))
        used = self._host_counts.get(bucket, 0)
        return max(0, cap - used)

    def can_request(self, host: str) -> tuple[bool, str]:
        if self.global_offline:
            return False, "offline"
        if host in self.tripped_hosts or self._host_bucket(host) in self.tripped_hosts:
            return False, "circuit_open"
        if time.monotonic() >= self._deadline:
            self.telemetry.record_trip("wall_clock_cap")
            return False, "budget_exhausted"
        if self.total_requests >= self.budget.max_requests:
            self.telemetry.record_trip("max_requests_per_run")
            return False, "budget_exhausted"
        if self.remaining_for_host(host) <= 0:
            self.telemetry.record_trip(f"host_budget:{host}")
            return False, "budget_exhausted"
        return True, "ok"

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        host = (urlparse(url).hostname or "").lower()
        bucket = self._host_bucket(host)
        with self._lock:
            ok, why = self.can_request(host)
            if not ok:
                return None, why
            hlock = self._host_locks.setdefault(bucket, threading.Lock())

        with hlock:
            with self._lock:
                ok, why = self.can_request(host)
                if not ok:
                    return None, why
                # Enforce serial per-host minimum pacing interval
                if self._pacing_enabled:
                    min_gap = self.budget.min_interval_by_host.get(bucket, 0.25)
                    last_ts = self._host_last_ts.get(bucket, 0.0)
                    wait_s = (last_ts + min_gap) - time.monotonic()
                    if wait_s > 0:
                        rem = self._deadline - time.monotonic()
                        if rem <= wait_s:
                            self.telemetry.record_trip("wall_clock_cap")
                            return None, "budget_exhausted"
                        time.sleep(wait_s)
                self.total_requests += 1
                self._host_counts[bucket] = self._host_counts.get(bucket, 0) + 1
                self.telemetry.record_request(host)
                self._host_last_ts[bucket] = time.monotonic()

            eff_params = dict(params) if params else None
            if method == "GET" and host in _WIKIMEDIA_HOSTS and eff_params is not None and "maxlag" not in eff_params:
                eff_params["maxlag"] = 5

            rem_s = max(0.5, self._deadline - time.monotonic())
            timeout = (min(self.budget.connect_timeout_s, rem_s), min(self.budget.read_timeout_s, rem_s))
            headers = {"User-Agent": self.user_agent}

            try:
                if self._transport is not None:
                    status, payload, resp_headers = self._transport(
                        method,
                        url,
                        params=eff_params,
                        json_body=json_body,
                        headers=headers,
                        timeout=timeout,
                    )
                else:
                    if method == "POST":
                        resp = self._session.post(url, json=json_body, headers=headers, timeout=timeout)
                    else:
                        resp = self._session.get(url, params=eff_params, headers=headers, timeout=timeout)
                    status = resp.status_code
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    try:
                        payload = resp.json() if status == 200 else None
                    except Exception:
                        payload = None
            except (requests.ConnectionError, requests.Timeout, OSError) as exc:
                if not self.had_any_online_response:
                    log.debug("Web transport error on %s (%s) — tripping offline circuit breaker", host, exc)
                    self.global_offline = True
                    self.telemetry.record_trip(f"offline:{host}")
                    return None, "offline"
                log.debug("Host transport error on %s (%s) after online responses — tripping host breaker only", host, exc)
                self.tripped_hosts.add(host)
                self.tripped_hosts.add(bucket)
                self.telemetry.record_trip(f"timeout:{host}")
                return None, "timeout_or_connect"
            except Exception as exc:
                log.debug("Unexpected web error on %s: %s", host, exc)
                return None, "http_error"

            # Any HTTP status code means the machine IS online
            self.had_any_online_response = True
            norm_headers = {str(k).lower(): str(v) for k, v in (resp_headers or {}).items()}
            if status in (429, 403, 503):
                ra = norm_headers.get("retry-after", "")
                self.tripped_hosts.add(host)
                self.tripped_hosts.add(bucket)
                self.telemetry.record_trip(f"http_{status}:{host}" + (f":retry_after={ra}" if ra else ""))
                log.debug("Host %s returned HTTP %d (Retry-After=%s) — host circuit breaker tripped", host, status, ra or "none")
                return None, "rate_limited"

            if status != 200 or not isinstance(payload, dict):
                return None, "http_error"

            # Detect MediaWiki API soft rate-limit / maxlag errors (HTTP 200 with error.code)
            err_code = str(((payload.get("error") or {}).get("code")) or "").lower()
            if err_code in ("ratelimited", "maxlag"):
                self.tripped_hosts.add(host)
                self.tripped_hosts.add(bucket)
                self.telemetry.record_trip(f"mw_{err_code}:{host}")
                log.debug("MediaWiki %s on %s — host circuit breaker tripped", err_code, host)
                return None, "rate_limited"

            return payload, "ok"

    def get_json(self, url: str, params: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        return self._request_json("GET", url, params=params)

    def post_json(self, url: str, json_body: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        return self._request_json("POST", url, json_body=json_body)


# ──────────────────────────────────────────────────────────────────────────────
#  Versioned Atomic Disk Cache (schema_version=2)
# ──────────────────────────────────────────────────────────────────────────────

def _cache_slug(query: str) -> str:
    """Collision-resistant cache filename stem: human-readable slug + short SHA-1 hash."""
    raw = unicodedata.normalize("NFKC", (query or "").strip())
    slug = re.sub(r"[^\w\-]+", "_", raw, flags=re.U).strip("_").lower()
    h = hashlib.sha1(raw.lower().encode("utf-8")).hexdigest()[:8]
    return f"{(slug or 'series')[:48]}_{h}"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    payload = dict(payload)
    payload["schema_version"] = CACHE_SCHEMA_VERSION
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def _quarantine_corrupt(path: Path, exc: Exception) -> None:
    bak = path.with_name(path.name + ".corrupt.bak")
    log.warning("Corrupt web cache file %s (%s) — moving to %s", path.name, exc, bak.name)
    try:
        os.replace(path, bak)
    except Exception:
        pass


def _read_versioned_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        _quarantine_corrupt(path, exc)
        return None
    if not isinstance(data, dict):
        _quarantine_corrupt(path, ValueError("top-level JSON is not an object"))
        return None
    if int(data.get("schema_version") or 0) != CACHE_SCHEMA_VERSION:
        # Legacy v1 cache file -> treat as expired so fresh v2 schema replaces it cleanly
        return None
    return data


def migrate_legacy_cache(cache_dir: Path) -> int:
    """Quarantine pre-v2 JSON cache files lacking `schema_version: 2`. Returns count migrated."""
    if not cache_dir or not cache_dir.exists():
        return 0
    moved = 0
    for p in list(cache_dir.glob("*.json")):
        if p.name.endswith(".bak"):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and int(data.get("schema_version") or 0) == CACHE_SCHEMA_VERSION:
                continue
        except Exception:
            pass
        try:
            os.replace(p, p.with_name(p.name + ".v1.bak"))
            moved += 1
        except Exception:
            pass
    return moved


# ──────────────────────────────────────────────────────────────────────────────
#  Series Query Normalization & AniList Character Splitting
# ──────────────────────────────────────────────────────────────────────────────

_SUBTITLE_SPLIT_RE = re.compile(r"(?:[～~―—]|[\s\u3000]+[-‐–−－]|(?<=[\u3040-\u9fff])[:：])")
_TITLE_MATCH_SPLIT_RE = re.compile(r"(?:[～~―—\(（]|[\s\u3000]+[-‐–−－]|(?<=[\u3040-\u9fff])[:：])")


def _is_valid_split_main(main: str) -> bool:
    """Accept split main titles only if long enough to avoid collapsing `Re:Zero` -> `Re` or `86―...` -> `86`."""
    mk = _norm_key(main)
    if not mk:
        return False
    return (has_japanese(main) and len(mk) >= 3) or (not has_japanese(main) and len(mk) >= 5)


def select_series_root(queries: Sequence[str]) -> str:
    """Pick the canonical shortest Japanese-bearing query as the series root key."""
    jp_queries = [q for q in queries if q and has_japanese(q)]
    pool = jp_queries or [q for q in queries if q]
    return min(pool, key=len) if pool else ""


def clean_series_queries(title: str, project_name: str = "") -> list[str]:
    """Derive clean Japanese series search queries from a book title & filename (stripping volume & author markers)."""
    queries: list[str] = []
    for raw in (title, project_name):
        s = unicodedata.normalize("NFKC", (raw or "").replace("_", " ")).strip()
        if not s or not has_japanese(s):
            continue
        s = _LEAD_IDX_RE.sub("", s).strip()
        for _ in range(4):
            s2 = _VOL_TAIL_RE.sub("", s).strip()
            if s2 == s:
                s2 = _TRAIL_PAREN_RE.sub("", s).strip()
            if s2 == s:
                break
            s = s2
        if len(s) >= 2 and s not in queries:
            queries.append(s)
        main = _SUBTITLE_SPLIT_RE.split(s, maxsplit=1)[0].strip()
        if main != s and _is_valid_split_main(main) and main not in queries:
            queries.append(main)
    return queries


def _norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = _VOL_TAIL_RE.sub("", s)
    return _NORM_STRIP_RE.sub("", s).lower()


def _char_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, (a or "").lower(), (b or "").lower(), autojunk=False).ratio()


def _titles_match(query: str, native_title: str) -> bool:
    q = _norm_key(query)
    n = _norm_key(native_title)
    if not q or not n:
        return False
    if q == n:
        return True
    raw_n = unicodedata.normalize("NFKC", native_title or "").strip()
    raw_q = unicodedata.normalize("NFKC", query or "").strip()
    n_raw_main = _TITLE_MATCH_SPLIT_RE.split(raw_n, maxsplit=1)[0].strip()
    q_raw_main = _TITLE_MATCH_SPLIT_RE.split(raw_q, maxsplit=1)[0].strip()
    n_main = _norm_key(n_raw_main)
    q_main = _norm_key(q_raw_main)
    if q_main and q_main == n_main and _is_valid_split_main(q_raw_main) and _is_valid_split_main(n_raw_main):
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

    if len(en_words) == 2:
        en_given, en_family = en_words[0], en_words[1]
        jp_parts = [p for p in re.split(r"[\s\u3000・=＝]+", jp_raw) if p]
        jp_fam, jp_giv = "", ""

        if len(jp_parts) == 2:
            p0_kata = all("\u30a0" <= ch <= "\u30ff" or ch == "ー" for ch in jp_parts[0])
            p1_kata = all("\u30a0" <= ch <= "\u30ff" or ch == "ー" for ch in jp_parts[1])
            if p0_kata and p1_kata:
                from . import jp_dict

                hep0 = jp_dict.kana_to_hepburn(jp_parts[0]) or ""
                hep1 = jp_dict.kana_to_hepburn(jp_parts[1]) or ""
                given_first_score = _char_sim(hep0, en_given) + _char_sim(hep1, en_family)
                family_first_score = _char_sim(hep0, en_family) + _char_sim(hep1, en_given)
                if given_first_score > family_first_score + 0.05:
                    jp_giv, jp_fam = jp_parts[0], jp_parts[1]
                elif family_first_score > given_first_score + 0.05:
                    jp_fam, jp_giv = jp_parts[0], jp_parts[1]
                elif any(sep in jp_raw for sep in ("・", "=", "＝")):
                    jp_giv, jp_fam = jp_parts[0], jp_parts[1]
                else:
                    jp_fam, jp_giv = jp_parts[0], jp_parts[1]
            elif any(sep in jp_raw for sep in ("・", "=", "＝")) and p0_kata:
                jp_giv, jp_fam = jp_parts[0], jp_parts[1]
            else:
                jp_fam, jp_giv = jp_parts[0], jp_parts[1]
        elif len(jp_parts) == 1:
            m = _KANJI_KANA_SPLIT_RE.match(jp_compact)
            if m:
                jp_fam, jp_giv = m.group(1), m.group(2)
            elif len(jp_compact) >= 3:
                from . import jp_dict

                best_split = 0
                best_sim = 0.0
                for k in range(2, len(jp_compact)):
                    pref = jp_compact[:k]
                    _rd, hep, _src = jp_dict.lookup_reading(pref, ruby_readings=ruby_readings)
                    if not hep:
                        hep = jp_dict.kana_to_hepburn(pref)
                    if hep:
                        sc = max(similarity(hep, en_family), _char_sim(hep, en_family))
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


# ──────────────────────────────────────────────────────────────────────────────
#  Series Context, Evidence Models & Unified Discovery + Bulk Harvest
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SeriesWebContext:
    """Discovered online reference endpoints + bulk-harvested cast for a Japanese series."""

    series_query: str
    status: str = "unknown"  # ok | unlisted_series | offline | unknown
    title_en: str = ""
    romaji: str = ""
    synonyms: list[str] = field(default_factory=list)
    fandom_domain: str = ""
    fandom_name: str = ""
    en_wiki_title: str = ""
    wikidata_qid: str = ""
    harvested_terms: dict[str, dict[str, str]] = field(default_factory=dict)  # jp -> {en, kind, gender, source, page_title}
    updated_at: float = 0.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SeriesWebContext":
        raw_ht = d.get("harvested_terms") or {}
        ht: dict[str, dict[str, str]] = {}
        if isinstance(raw_ht, dict):
            for k, v in raw_ht.items():
                if isinstance(v, dict) and v.get("en"):
                    ht[str(k)] = {str(kk): str(vv) for kk, vv in v.items()}
        return cls(
            series_query=str(d.get("series_query") or ""),
            status=str(d.get("status") or ("ok" if (d.get("fandom_domain") or d.get("title_en") or d.get("en_wiki_title")) else "unknown")),
            title_en=str(d.get("title_en") or ""),
            romaji=str(d.get("romaji") or ""),
            synonyms=[str(x) for x in (d.get("synonyms") or []) if x],
            fandom_domain=str(d.get("fandom_domain") or ""),
            fandom_name=str(d.get("fandom_name") or ""),
            en_wiki_title=str(d.get("en_wiki_title") or ""),
            wikidata_qid=str(d.get("wikidata_qid") or ""),
            harvested_terms=ht,
            updated_at=float(d.get("updated_at") or 0.0),
        )


@dataclass
class TermWebEvidence:
    """Authoritative online evidence for a single Japanese glossary term."""

    jp: str
    source: str  # fandom | en_wikipedia | ja_wikipedia | wikidata | anilist | bulk_wiki
    page_title: str
    url: str = ""
    official_candidates: list[str] = field(default_factory=list)
    snippet: str = ""
    exact_jp_match: bool = False
    authority: str = "medium"  # high (exact {{Nihongo}}/infobox/langlink) | medium | low

    def best_en(self) -> str:
        return self.official_candidates[0] if self.official_candidates else ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TermWebEvidence":
        return cls(
            jp=str(d.get("jp") or ""),
            source=str(d.get("source") or ""),
            page_title=str(d.get("page_title") or ""),
            url=str(d.get("url") or ""),
            official_candidates=[str(x) for x in (d.get("official_candidates") or []) if x],
            snippet=str(d.get("snippet") or ""),
            exact_jp_match=bool(d.get("exact_jp_match", False)),
            authority=str(d.get("authority") or ("high" if d.get("exact_jp_match") else "medium")),
        )


def _query_anilist(
    queries: list[str],
    *,
    name_order: str = "western",
    ruby_readings: dict[str, str] | None = None,
    timeout_s: float = 8.0,
    client: RateLimitedWebClient | None = None,
) -> tuple[str | None, list[GlossaryTerm]]:
    """Query AniList GraphQL API for an official English title and character cast (max 2 queries)."""
    owns = client is None
    web = client if client is not None else RateLimitedWebClient(budget=RequestBudget(max_requests=4, read_timeout_s=timeout_s))
    try:
        meta, terms = _query_anilist_unified(queries[:2], web=web, name_order=name_order, ruby_readings=ruby_readings)
        return (meta.get("title_en") or None), terms
    finally:
        if owns:
            web.close()


def _query_anilist_unified(
    queries: list[str],
    *,
    web: RateLimitedWebClient,
    name_order: str = "western",
    ruby_readings: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[GlossaryTerm]]:
    """Single-pass AniList query returning both series metadata (title, romaji, synonyms) AND character cast."""
    format_rank = {"NOVEL": 3, "MANGA": 2, "ONE_SHOT": 2, "TV": 1, "MOVIE": 1, "OVA": 1}
    best_media: dict[str, Any] | None = None
    best_score = -1
    all_synonyms: list[str] = []
    all_romaji: list[str] = []
    all_english: list[str] = []

    # Try base series query first if spinoff query failed, capping at 2 AniList POSTs max
    for q in queries[:2]:
        data, st = web.post_json(ANILIST_URL, {"query": _ANILIST_QUERY, "variables": {"search": q}})
        if st in ("offline", "rate_limited", "budget_exhausted", "circuit_open"):
            break
        if not data:
            continue
        media_list = (data.get("data") or {}).get("Page", {}).get("media") or []
        for m in media_list:
            t_obj = m.get("title") or {}
            native = (t_obj.get("native") or "").strip()
            if not _titles_match(q, native):
                continue
            en_t = (t_obj.get("english") or "").strip()
            rom_t = (t_obj.get("romaji") or "").strip()
            if en_t and not has_japanese(en_t) and en_t not in all_english:
                all_english.append(en_t)
            if rom_t and not has_japanese(rom_t) and rom_t not in all_romaji:
                all_romaji.append(rom_t)
            for syn in (m.get("synonyms") or []):
                syn_s = str(syn or "").strip()
                if syn_s and not has_japanese(syn_s) and syn_s not in all_synonyms:
                    all_synonyms.append(syn_s)
            nodes = (m.get("characters") or {}).get("nodes") or []
            sc = format_rank.get(str(m.get("format") or ""), 0) * 100 + len(nodes)
            if sc > best_score:
                best_score = sc
                best_media = m
        if best_media is not None and len(((best_media.get("characters") or {}).get("nodes") or [])) >= 3:
            break

    title_en = ""
    romaji = ""
    terms: list[GlossaryTerm] = []
    seen_jp: set[str] = set()

    if best_media:
        t_obj = best_media.get("title") or {}
        en_c = (t_obj.get("english") or "").strip()
        rom_c = (t_obj.get("romaji") or "").strip()
        if en_c and not has_japanese(en_c):
            title_en = en_c
        if rom_c and not has_japanese(rom_c):
            romaji = rom_c
        effective_title = title_en or romaji
        native_title = (t_obj.get("native") or "").strip()
        if native_title and effective_title and len(native_title) >= 2:
            terms.append(
                GlossaryTerm(
                    jp=native_title,
                    en=effective_title,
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

    if not title_en and all_english:
        title_en = all_english[0]
    if not romaji and all_romaji:
        romaji = all_romaji[0]
    for extra in all_english + all_romaji:
        if extra and extra != title_en and extra != romaji and extra not in all_synonyms:
            all_synonyms.append(extra)
    return {"title_en": title_en or romaji, "romaji": romaji, "synonyms": all_synonyms[:12]}, terms


def _query_wikipedia_title(
    queries: list[str],
    *,
    timeout_s: float = 8.0,
    client: RateLimitedWebClient | None = None,
) -> str | None:
    """Look up the official English title of a Japanese book via ja.wikipedia generator=search (1 GET per query)."""
    owns = client is None
    web = client if client is not None else RateLimitedWebClient(budget=RequestBudget(max_requests=4, read_timeout_s=timeout_s))
    try:
        meta = _query_wiki_and_wikidata_meta(queries[:2], web=web, fetch_wikidata=False)
        return meta.get("en_wiki_title") or None
    finally:
        if owns:
            web.close()


_ORIG_QUERY_ANILIST = _query_anilist
_ORIG_QUERY_WIKIPEDIA_TITLE = _query_wikipedia_title


def _query_wiki_and_wikidata_meta(
    queries: list[str],
    *,
    web: RateLimitedWebClient,
    fetch_wikidata: bool = True,
) -> dict[str, Any]:
    """Combined 1-call JA Wikipedia `generator=search` + `langlinks|pageprops`, plus optional 1-call Wikidata P6262."""
    en_title = ""
    qid = ""
    fandom_slugs: list[str] = []

    # Try shortest base series title FIRST (e.g. "無職転生" before "無職転生 ～蛇足編～" or long filename slugs)
    by_len = sorted(queries, key=len)
    ordered = list(dict.fromkeys([by_len[0], queries[0]])) if len(queries) > 1 else queries[:1]
    for q in ordered[:2]:
        data, st = web.get_json(
            JA_WIKI_API,
            {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": q,
                "gsrlimit": 3,
                "prop": "langlinks|pageprops",
                "lllang": "en",
                "ppprop": "wikibase_item",
            },
        )
        if st in ("offline", "rate_limited", "budget_exhausted", "circuit_open"):
            break
        pages = ((data or {}).get("query") or {}).get("pages") or {}
        # Prefer pages ordered by generator index
        sorted_pages = sorted(
            (pg for pg in pages.values() if isinstance(pg, dict)),
            key=lambda pg: int(pg.get("index") or 999),
        )
        for pg in sorted_pages:
            ja_t = str(pg.get("title") or "")
            if not _titles_match(q, ja_t):
                continue
            lls = pg.get("langlinks") or []
            if lls and not en_title:
                cand = str(lls[0].get("*") or "").strip()
                cand = re.sub(
                    r"\s*\([^)]*(?:novel|manga|book|series|film|anime)[^)]*\)\s*$",
                    "",
                    cand,
                    flags=re.I,
                ).strip()
                if cand and not has_japanese(cand):
                    en_title = cand
            pp = pg.get("pageprops") or {}
            if pp.get("wikibase_item") and not qid:
                qid = str(pp["wikibase_item"]).strip()
            if en_title or qid:
                break
        if en_title or qid:
            break

    if fetch_wikidata and qid:
        wd, _st = web.get_json(
            WIKIDATA_API,
            {"action": "wbgetentities", "ids": qid, "props": "claims", "format": "json"},
        )
        claims = ((wd or {}).get("entities") or {}).get(qid, {}).get("claims") or {}
        for c in claims.get("P6262") or []:
            val = str(((c.get("mainsnak") or {}).get("datavalue") or {}).get("value") or "").strip()
            if ":" in val:
                slug = val.split(":", 1)[0].strip().lower()
                if slug and slug not in _GENERIC_FANDOM_WIKIS and slug not in fandom_slugs:
                    fandom_slugs.append(slug)

    return {"en_wiki_title": en_title, "wikidata_qid": qid, "fandom_slugs": fandom_slugs}


def _candidate_fandom_slugs(
    p6262_slugs: Sequence[str],
    romaji: str,
    title_en: str,
    synonyms: Sequence[str],
) -> list[str]:
    """Generate ranked candidate `<slug>.fandom.com` subdomains (capped tightly to avoid probe storms)."""
    cands: list[str] = []

    def add(s: str) -> None:
        s = s.strip("-").lower()
        if s and 3 <= len(s) <= 42 and s not in _GENERIC_FANDOM_WIKIS and s not in cands:
            cands.append(s)

    for s in p6262_slugs:
        add(re.sub(r"[^a-z0-9\-]+", "", s.lower()))

    raws = [x for x in [romaji, title_en, *synonyms] if x and not has_japanese(x)]
    for raw in raws:
        parts: list[str] = []
        m = re.match(r"^(.{4,}?)\s*(?:[:：]|[-‐–—]\s|[～~])", raw)
        if m:
            parts.append(m.group(1))
        parts.append(raw)
        for p in parts:
            low = p.lower()
            add(re.sub(r"[^a-z0-9]+", "", low))
            add(re.sub(r"[^a-z0-9]+", "-", low))
            words = [w for w in re.split(r"[^a-z0-9]+", low) if w]
            if len(words) >= 2:
                add(words[0] + words[1])
            if words and len(words[0]) >= 5:
                add(words[0])
    return cands[:4]


def _verify_fandom_wiki(
    slug: str,
    verify_jp_terms: Sequence[str],
    *,
    from_p6262: bool,
    web: RateLimitedWebClient,
) -> tuple[str, str] | None:
    """Verify `<slug>.fandom.com` in <=2 requests using siteinfo + 1 combined OR-search requiring strong JP overlap."""
    domain = f"{slug}.fandom.com"
    api = f"https://{domain}/api.php"
    info, st = web.get_json(
        api,
        {"action": "query", "meta": "siteinfo", "siprop": "general|statistics", "format": "json"},
    )
    if st != "ok" or not info:
        return None
    general = (info.get("query") or {}).get("general") or {}
    stats = (info.get("query") or {}).get("statistics") or {}
    if str(general.get("lang") or "").lower() != "en":
        return None
    if int(stats.get("articles") or 0) < 15:
        return None
    sitename = str(general.get("sitename") or domain).strip()

    probes = [t.strip() for t in verify_jp_terms if t and has_japanese(t) and len(t.strip()) >= 2][:4]
    if not probes:
        return (domain, sitename) if from_p6262 else None

    # 1 combined OR-search GET instead of 4 sequential probe GETs
    or_query = " OR ".join(f'"{p}"' for p in probes)
    res, st2 = web.get_json(
        api,
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": or_query,
            "gsrlimit": 5,
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "rvsection": "0",
            "format": "json",
        },
    )
    if st2 != "ok" or not res:
        return None
    pages = ((res.get("query") or {}).get("pages") or {}).values()
    if not pages:
        return None

    # Count how many DISTINCT book probes appear across returned pages (blocks wrong-franchise collisions!)
    matched_probes: set[str] = set()
    for pg in pages:
        if not isinstance(pg, dict):
            continue
        revs = pg.get("revisions") or []
        txt = (((revs[0].get("slots") or {}).get("main") or {}).get("*") or revs[0].get("*") or "") if revs else ""
        for p in probes:
            if p in txt:
                matched_probes.add(p)
    # Require >=2 distinct probes for guessed slugs, or >=1 probe when Wikidata P6262 explicitly linked this slug (or sitename matches slug cleanly)
    sn_norm = re.sub(r"[^a-z0-9]+", "", sitename.lower().replace("wiki", ""))
    slug_norm = re.sub(r"[^a-z0-9]+", "", slug.lower())
    min_needed = 1 if (from_p6262 or len(probes) == 1 or (sn_norm and sn_norm == slug_norm)) else 2
    if len(matched_probes) >= min_needed:
        return domain, sitename
    return None


def _harvest_en_wiki_character_list(
    en_wiki_title: str,
    *,
    web: RateLimitedWebClient,
) -> dict[str, dict[str, str]]:
    """Bulk-harvest `{{Nihongo|English|Japanese}}` pairs from EN Wikipedia's series character list in 1 GET."""
    if not en_wiki_title or has_japanese(en_wiki_title):
        return {}
    base = en_wiki_title.split(":", 1)[0].strip()
    if not base:
        return {}
    cand_titles = f"List of {base} characters|{en_wiki_title}"
    data, st = web.get_json(
        EN_WIKI_API,
        {
            "action": "query",
            "format": "json",
            "titles": cand_titles,
            "redirects": 1,
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
        },
    )
    if st != "ok" or not data:
        return {}
    harvested: dict[str, dict[str, str]] = {}
    for pg in (((data.get("query") or {}).get("pages")) or {}).values():
        if not isinstance(pg, dict) or "missing" in pg:
            continue
        page_title = str(pg.get("title") or "")
        revs = pg.get("revisions") or []
        if not revs:
            continue
        wikitext = ((revs[0].get("slots") or {}).get("main") or {}).get("*") or revs[0].get("*") or ""
        for m in _NIHONGO_RE.finditer(wikitext):
            parts = [p.strip() for p in m.group(1).split("|")]
            if len(parts) < 2:
                continue
            en_part = _clean_wikitext(parts[0]).strip(" \"'.,;:")
            jp_part = _clean_wikitext(parts[1]).strip(" \u3000・")
            if not en_part or not jp_part or has_japanese(en_part) or not has_japanese(jp_part):
                continue
            if len(jp_part) < 2 or len(jp_part) > 24 or len(en_part) > 60:
                continue
            if jp_part not in harvested:
                harvested[jp_part] = {
                    "en": en_part,
                    "kind": "person",
                    "source": "bulk_wiki",
                    "page_title": page_title,
                }
            if len(harvested) >= 200:
                break
    return harvested


def discover_series_web_context(
    *,
    title: str,
    project_name: str = "",
    cache_dir: Path,
    sample_jp_terms: Sequence[str] = (),
    name_order: str = "western",
    ruby_readings: dict[str, str] | None = None,
    positive_ttl_days: int = 30,
    negative_ttl_days: int = 7,
    web: RateLimitedWebClient | None = None,
    timeout_s: float = 6.0,
) -> SeriesWebContext:
    """Discover & atomically cache series endpoints + bulk cast (with positive & negative TTLs)."""
    queries = clean_series_queries(title, project_name)
    if not queries:
        return SeriesWebContext(series_query="")

    cache_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    pos_ttl = max(3600.0, float(positive_ttl_days) * 86400.0)
    neg_ttl = max(3600.0, float(negative_ttl_days) * 86400.0)

    # Scan all queries for a fresh positive hit BEFORE accepting any negative hit (prevents spinoff negative-cache shadowing).
    neg_hit: SeriesWebContext | None = None
    for q in queries:
        cpath = cache_dir / f"{_cache_slug(q)}_ctx.json"
        raw = _read_versioned_json(cpath)
        if raw is None:
            continue
        cached = SeriesWebContext.from_dict(raw)
        age = max(0.0, now - cached.updated_at)
        if cached.status == "ok" and age < pos_ttl:
            if web is not None:
                web.telemetry.cache_hits_pos += 1
            return cached
        if cached.status == "unlisted_series" and age < neg_ttl and neg_hit is None:
            neg_hit = cached
    if neg_hit is not None:
        if web is not None:
            web.telemetry.cache_hits_neg += 1
        return neg_hit

    owns = web is None
    client = web if web is not None else RateLimitedWebClient(budget=RequestBudget(max_requests=10, read_timeout_s=timeout_s))
    try:
        al_meta, al_terms = _query_anilist_unified(
            queries,
            web=client,
            name_order=name_order,
            ruby_readings=ruby_readings,
        )
        wiki_meta = _query_wiki_and_wikidata_meta(queries, web=client, fetch_wikidata=True) if not client.global_offline else {
            "en_wiki_title": "", "wikidata_qid": "", "fandom_slugs": []
        }

        title_en = al_meta["title_en"] or wiki_meta["en_wiki_title"]
        romaji = al_meta["romaji"]
        synonyms = al_meta["synonyms"]
        en_wiki_title = wiki_meta["en_wiki_title"]
        wikidata_qid = wiki_meta["wikidata_qid"]
        p6262_set = set(wiki_meta["fandom_slugs"])

        fandom_domain = ""
        fandom_name = ""
        series_root = select_series_root(queries)
        if not client.global_offline and (p6262_set or title_en or romaji or synonyms):
            slugs = _candidate_fandom_slugs(wiki_meta["fandom_slugs"], romaji, title_en, synonyms)
            verify_probes: list[str] = []
            # Prioritize shortest base series name + real character/entity terms (never raw filename slugs!)
            for p in [series_root, *sample_jp_terms, queries[0]]:
                p_clean = (p or "").strip()
                if p_clean and has_japanese(p_clean) and len(p_clean) >= 2 and p_clean not in verify_probes:
                    verify_probes.append(p_clean)
            # Check at most 2 candidate slugs to keep discovery strictly bounded
            for slug in slugs[:2]:
                if client.global_offline or client.remaining_total() <= 1:
                    break
                hit = _verify_fandom_wiki(slug, verify_probes, from_p6262=(slug in p6262_set), web=client)
                if hit:
                    fandom_domain, fandom_name = hit
                    break

        harvested: dict[str, dict[str, str]] = {}
        for t in al_terms:
            harvested[t.jp] = {
                "en": t.en,
                "kind": t.kind,
                "gender": t.gender,
                "notes": t.notes,
                "source": "anilist",
                "page_title": title_en or romaji or queries[0],
            }
        if en_wiki_title and not client.global_offline and client.remaining_total() >= 2:
            wiki_bulk = _harvest_en_wiki_character_list(en_wiki_title, web=client)
            for jp_k, info in wiki_bulk.items():
                harvested.setdefault(jp_k, info)

        has_any_hit = bool(fandom_domain or title_en or en_wiki_title or wikidata_qid or harvested)
        if has_any_hit:
            status = "ok"
        elif client.had_any_online_response and not client.global_offline:
            status = "unlisted_series"
        else:
            status = "offline"

        ctx = SeriesWebContext(
            series_query=series_root,
            status=status,
            title_en=title_en,
            romaji=romaji,
            synonyms=synonyms,
            fandom_domain=fandom_domain,
            fandom_name=fandom_name,
            en_wiki_title=en_wiki_title,
            wikidata_qid=wikidata_qid,
            harvested_terms=harvested,
            updated_at=now,
        )
        # Write BOTH positive ("ok") and negative ("unlisted_series") cache entries; never poison cache when offline!
        if status in ("ok", "unlisted_series"):
            for q in {queries[0], series_root}:
                if not q:
                    continue
                cpath = cache_dir / f"{_cache_slug(q)}_ctx.json"
                try:
                    _atomic_write_json(cpath, asdict(ctx))
                except Exception as exc:
                    log.debug("Failed to write series cache %s: %s", cpath.name, exc)
        return ctx
    finally:
        if owns:
            client.close()


def fetch_web_glossary(
    *,
    title: str,
    project_name: str = "",
    cache_dir: Path,
    name_order: str = "western",
    ruby_readings: dict[str, str] | None = None,
    timeout_s: float = 8.0,
    positive_ttl_days: int = 30,
    negative_ttl_days: int = 7,
    user_agent: str = DEFAULT_USER_AGENT,
    web: RateLimitedWebClient | None = None,
) -> tuple[Path | None, str | None, int]:
    """Fetch & cache official English title + character cast from AniList / Wikipedia JP->EN.

    Shares `RateLimitedWebClient`, atomic cache writes, and negative TTL caching.
    Returns `(cache_yaml_path_or_None, official_title_en_or_None, num_terms)`.
    """
    queries = clean_series_queries(title, project_name)
    if not queries:
        return None, None, 0

    cache_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    pos_ttl = max(3600.0, float(positive_ttl_days) * 86400.0)
    neg_ttl = max(3600.0, float(negative_ttl_days) * 86400.0)

    series_root = select_series_root(queries)

    # 1. Check YAML cache across ALL queries for a fresh positive hit BEFORE accepting any negative hit
    yaml_neg_hit = False
    for q in queries:
        for stem in (_cache_slug(q), re.sub(r"[^\w\-]+", "_", q.strip(), flags=re.U).strip("_").lower()[:60]):
            cpath = cache_dir / f"{stem}.yaml"
            if not cpath.exists():
                continue
            try:
                raw = yaml.safe_load(cpath.read_text(encoding="utf-8")) or {}
                if not isinstance(raw, dict):
                    continue
                ts = float(raw.get("updated_at") or cpath.stat().st_mtime)
                age = max(0.0, now - ts)
                if raw.get("status") == "unlisted_series":
                    if age < neg_ttl:
                        yaml_neg_hit = True
                    continue
                if age < pos_ttl or "updated_at" not in raw:
                    cached_title = str(raw.get("title_en") or "").strip() or None
                    gl = Glossary.load_yaml(cpath, force_locked=True)
                    return (cpath if len(gl) > 0 else None), cached_title, len(gl)
            except Exception:
                pass

    # 2. Share discovery via `discover_series_web_context()` so *_ctx.json and *.yaml never double-query AniList/Wikipedia
    ctx_neg_hit = False
    for q in queries:
        raw_ctx = _read_versioned_json(cache_dir / f"{_cache_slug(q)}_ctx.json")
        if raw_ctx is None:
            continue
        cached_ctx = SeriesWebContext.from_dict(raw_ctx)
        age = max(0.0, now - cached_ctx.updated_at)
        if cached_ctx.status == "ok" and age < pos_ttl:
            al_terms = [
                GlossaryTerm(
                    jp=jp_k,
                    en=str(info.get("en") or ""),
                    kind=str(info.get("kind") or "person"),
                    gender=str(info.get("gender") or "unknown"),
                    notes=str(info.get("notes") or "official character name (AniList)"),
                    source="web:anilist",
                    locked=True,
                )
                for jp_k, info in (cached_ctx.harvested_terms or {}).items()
                if isinstance(info, dict) and info.get("source") == "anilist" and info.get("en")
            ]
            cpath = cache_dir / f"{_cache_slug(series_root or queries[0])}.yaml"
            if al_terms or cached_ctx.title_en:
                header = (
                    f"# Auto-fetched web glossary cache for: {series_root or queries[0]}\n"
                    "# Source: AniList GraphQL / Wikipedia JP->EN. Edit freely or set `locked: false` to override.\n\n"
                )
                payload: dict[str, Any] = {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "source_query": series_root or queries[0],
                    "status": "ok",
                    "updated_at": cached_ctx.updated_at or now,
                    "title_en": cached_ctx.title_en or "",
                    "terms": [t.to_yaml_dict() for t in al_terms],
                }
                _atomic_write_text(cpath, header + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=120))
                return (cpath if al_terms else None), (cached_ctx.title_en or None), len(al_terms)
            return None, None, 0
        if cached_ctx.status == "unlisted_series" and age < neg_ttl:
            ctx_neg_hit = True
    if yaml_neg_hit or ctx_neg_hit:
        return None, None, 0

    owns = web is None
    client = web if web is not None else RateLimitedWebClient(
        budget=RequestBudget(max_requests=8, read_timeout_s=timeout_s),
        user_agent=user_agent,
    )
    try:
        if _query_anilist is _ORIG_QUERY_ANILIST and _query_wikipedia_title is _ORIG_QUERY_WIKIPEDIA_TITLE:
            ctx = discover_series_web_context(
                title=title,
                project_name=project_name,
                cache_dir=cache_dir,
                name_order=name_order,
                ruby_readings=ruby_readings,
                positive_ttl_days=positive_ttl_days,
                negative_ttl_days=negative_ttl_days,
                web=client,
                timeout_s=timeout_s,
            )
            title_en = ctx.title_en or None
            terms = [
                GlossaryTerm(
                    jp=jp_k,
                    en=str(info.get("en") or ""),
                    kind=str(info.get("kind") or "person"),
                    gender=str(info.get("gender") or "unknown"),
                    notes=str(info.get("notes") or "official character name (AniList)"),
                    source="web:anilist",
                    locked=True,
                )
                for jp_k, info in (ctx.harvested_terms or {}).items()
                if isinstance(info, dict) and info.get("source") == "anilist" and info.get("en")
            ]
            ctx_unlisted = ctx.status == "unlisted_series"
        else:
            title_en, terms = _query_anilist(
                queries,
                name_order=name_order,
                ruby_readings=ruby_readings,
                timeout_s=timeout_s,
                client=client,
            )
            if not title_en and not client.global_offline:
                title_en = _query_wikipedia_title(queries, timeout_s=timeout_s, client=client)
            ctx_unlisted = False

        cpath = cache_dir / f"{_cache_slug(series_root or queries[0])}.yaml"
        if not terms and not title_en:
            # Cache negative result if we received valid online responses (prevents unlisted-novel re-query loops)
            if ctx_unlisted or (client.had_any_online_response and not client.global_offline):
                neg_payload = {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "source_query": series_root or queries[0],
                    "status": "unlisted_series",
                    "updated_at": now,
                    "title_en": "",
                    "terms": [],
                }
                try:
                    _atomic_write_text(cpath, yaml.safe_dump(neg_payload, allow_unicode=True, sort_keys=False))
                except Exception:
                    pass
            return None, None, 0

        header = (
            f"# Auto-fetched web glossary cache for: {series_root or queries[0]}\n"
            "# Source: AniList GraphQL / Wikipedia JP->EN. Edit freely or set `locked: false` to override.\n\n"
        )
        payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "source_query": series_root or queries[0],
            "status": "ok",
            "updated_at": now,
            "title_en": title_en or "",
            "terms": [t.to_yaml_dict() for t in terms],
        }
        _atomic_write_text(
            cpath,
            header + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False, width=120),
        )
        return (cpath if terms else None), title_en, len(terms)
    finally:
        if owns:
            client.close()


# ──────────────────────────────────────────────────────────────────────────────
#  Wikitext Parsing & Candidate Ranking (Tightened Precision)
# ──────────────────────────────────────────────────────────────────────────────

def _clean_wikitext(raw: str) -> str:
    s = _REF_RE.sub("", raw or "")
    s = _WIKILINK_RE.sub(r"\1", s)
    s = re.sub(r"\{\{[Nn]ihongo\|([^|}]+)(?:\|[^{}]*)?\}\}", r"\1", s)
    s = _HTML_TAG_RE.sub("", s)
    s = re.sub(r"'{2,3}", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _looks_like_raw_romaji(en_cand: str, jp: str) -> bool:
    """True when `en_cand` looks like raw Japanese katakana romaji (e.g. 'Sukeakoto' for スケアコート)."""
    from . import jp_dict

    katas = _KATAKANA_SEQ_RE.findall(jp)
    if not katas:
        return False
    words = [w.lower() for w in _EN_WORD_RE.findall(en_cand) if w.lower() not in _ROMAN_SMALL_STOP]
    if not words:
        return False
    for kata in katas:
        hep = (jp_dict.kana_to_hepburn(kata) or "").lower()
        if len(hep) < 5:
            continue
        for w in words:
            if len(w) >= 5 and _char_sim(w, hep) >= 0.86:
                if re.search(r"(?:[aeiou]{2}|koto|moru|suto|shon|buru|dor[au]|teru|furu|puru)$", w):
                    return True
    return False


def _match_component_word(jp: str, multi_word_en: str) -> str | None:
    """If `jp` is a single katakana name/surname (e.g. グリモル) and `multi_word_en` is 'Cliff Grimoire', return 'Grimoire'."""
    from . import jp_dict

    if len(jp) < 3 or any(ch in jp for ch in ("・", " ", "\u3000", "の")):
        return None
    words = [w for w in re.split(r"\s+", multi_word_en.strip()) if w and w[0].isupper() and len(w) >= 3]
    if len(words) < 2:
        return None
    _rk, hep, _src = jp_dict.lookup_reading(jp)
    if not hep:
        hep = jp_dict.kana_to_hepburn(jp)
    if not hep or len(hep) < 4:
        return None
    # Also compare epenthetic-vowel-trimmed katakana Hepburn (e.g. peterugiusu -> petergius)
    hep_trim = re.sub(r"(?<=[bcdfghjklmnpqrstvwxyz])u(?=[bcdfghjklmnpqrstvwxyz]|$)", "", hep.lower())
    best_w = ""
    best_sc = 0.0
    for w in words:
        w_low = w.lower()
        sc = max(_char_sim(hep.lower(), w_low), _char_sim(hep_trim, w_low))
        if sc > best_sc:
            best_sc = sc
            best_w = w
    if best_w and best_sc >= 0.70:
        return best_w
    return None


def _rank_english_candidates(jp: str, raw_candidates: Sequence[str], *, preferred: set[str] | None = None) -> list[str]:
    """Deduplicate and rank extracted English candidates, preferring official localized forms over raw romaji."""
    pref = {p.lower() for p in (preferred or set())}
    cleaned: list[str] = []
    seen_low: set[str] = set()
    for c in raw_candidates:
        s = re.sub(r"\s+", " ", (c or "").strip(" \"'“”.,;:()[]"))
        s = re.sub(r"\s*\([^)]*(?:novel|anime|manga|character|light novel|web novel)[^)]*\)\s*$", "", s, flags=re.I).strip()
        if not s or len(s) < 2 or len(s) > 70 or has_japanese(s):
            continue
        if not re.search(r"[A-Za-z]", s):
            continue
        low = s.lower()
        if low not in seen_low:
            seen_low.add(low)
            cleaned.append(s)

    if len(cleaned) <= 1:
        return cleaned

    has_non_romaji_pref = any((c.lower() in pref) and not _looks_like_raw_romaji(c, jp) for c in cleaned)

    def score(c: str) -> tuple[int, int, int]:
        is_romaji = _looks_like_raw_romaji(c, jp) if has_non_romaji_pref else False
        is_pref = c.lower() in pref
        jp_compound = "の" in jp or "・" in jp or len(jp) >= 6
        word_bonus = 1 if (jp_compound and " " in c) else 0
        return (0 if is_romaji else 1, 1 if is_pref else 0, word_bonus)

    return sorted(cleaned, key=score, reverse=True)


def extract_fandom_evidence(
    jp: str,
    page_title: str,
    wikitext: str,
    fandom_domain: str,
) -> TermWebEvidence | None:
    """Parse Fandom MediaWiki section-0 wikitext for `jp`. Requires exact `jp` occurrence to prevent false positives."""
    if not wikitext or not page_title:
        return None
    exact_jp = jp in wikitext
    if not exact_jp:
        return None

    candidates: list[str] = []
    preferred: set[str] = set()
    snippet_parts: list[str] = []
    has_nihongo_or_infobox_jp = False

    # 1. Explicit {{Nihongo|'''English'''|JP|...}} template matches (highest authority)
    for m in _NIHONGO_RE.finditer(wikitext):
        parts = [p.strip() for p in m.group(1).split("|")]
        if len(parts) >= 2 and (jp in parts[1] or (parts[1] and parts[1] in jp)):
            en_part = _clean_wikitext(parts[0])
            if en_part and not has_japanese(en_part):
                candidates.append(en_part)
                preferred.add(en_part)
                has_nihongo_or_infobox_jp = True

    # 2. Infobox key=value fields (keep spoiler-free identity fields only)
    infobox_lines: list[str] = []
    for line in wikitext.splitlines()[:60]:
        lm = re.match(r"^\|\s*([^=|]{1,28}?)\s*=\s*(.+)$", line.strip())
        if not lm:
            continue
        k_low = lm.group(1).strip().lower()
        val = _clean_wikitext(lm.group(2).strip())
        if not val:
            continue
        if k_low in ("name", "epithet", "title", "alias", "aliases", "english", "official", "ln", "light novel"):
            infobox_lines.append(f"{lm.group(1).strip()}={val}")
            if k_low in ("epithet", "english", "official") and not has_japanese(val) and len(val) <= 60:
                candidates.append(val)
        elif k_low in ("kanji", "japanese", "jp", "name (kanji)", "romaji", "gender"):
            infobox_lines.append(f"{lm.group(1).strip()}={val}")
            if jp in val:
                has_nihongo_or_infobox_jp = True
    if infobox_lines:
        snippet_parts.append("Infobox: " + "; ".join(infobox_lines[:7]))

    # 3. Lead prose paragraph (first non-template paragraph after infobox)
    lead_lines: list[str] = []
    brace_depth = 0
    for line in wikitext.splitlines():
        s = line.strip()
        if s.startswith("=="):
            break
        brace_depth += s.count("{{") - s.count("}}")
        if brace_depth > 0 or s.startswith("{{") or s.startswith("|") or s.startswith("}}") or s.startswith("[[File:") or s.startswith("[[Category:"):
            continue
        if s:
            lead_lines.append(s)
            if len(" ".join(lead_lines)) >= 320:
                break
    lead_raw = " ".join(lead_lines)

    aka_hits: list[str] = []
    for am in _AKA_BOLD_RE.finditer(lead_raw):
        alias = _clean_wikitext(am.group(1)).strip(" ,;.")
        if alias and not has_japanese(alias):
            aka_hits.append(alias)
    if not aka_hits:
        for am in _AKA_PLAIN_RE.finditer(lead_raw):
            alias = _clean_wikitext(am.group(1)).strip(" ,;.")
            if alias and not has_japanese(alias):
                aka_hits.append(alias)
    for alias in aka_hits:
        candidates.append(alias)
        preferred.add(alias)

    for bm in _BOLD_RE.finditer(lead_raw):
        b_clean = _clean_wikitext(bm.group(1))
        if b_clean and not has_japanese(b_clean):
            comp_b = _match_component_word(jp, b_clean)
            if comp_b:
                candidates.append(comp_b)
                preferred.add(comp_b)
            else:
                candidates.append(b_clean)

    lead_clean = _clean_wikitext(lead_raw)
    if lead_clean:
        snippet_parts.append("Lead: " + lead_clean[:320])

    # 4. Page title itself (or matching surname/given-name component if `jp` is a single component)
    clean_pt = re.sub(r"\s*\([^)]+\)\s*$", "", page_title).strip()
    if clean_pt and not has_japanese(clean_pt):
        comp = _match_component_word(jp, clean_pt)
        if comp:
            candidates.append(comp)
            preferred.add(comp)
        else:
            candidates.append(clean_pt)

    if not any(ch in jp for ch in ("・", " ", "\u3000", "の")):
        collapsed: list[str] = []
        for c in candidates:
            comp_c = _match_component_word(jp, c)
            if comp_c:
                collapsed.append(comp_c)
                preferred.add(comp_c)
            else:
                collapsed.append(c)
        candidates = collapsed

    ranked = _rank_english_candidates(jp, candidates, preferred=preferred)
    if not ranked:
        return None
    url = f"https://{fandom_domain}/wiki/{page_title.replace(' ', '_')}"
    return TermWebEvidence(
        jp=jp,
        source="fandom",
        page_title=page_title,
        url=url,
        official_candidates=ranked[:5],
        snippet=" | ".join(snippet_parts)[:480],
        exact_jp_match=True,
        authority="high" if has_nihongo_or_infobox_jp else "medium",
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Single-Call Fandom Generator + 50-Title Batched Wikimedia / Wikidata Lookups
# ──────────────────────────────────────────────────────────────────────────────

def _lookup_fandom_term_single_call(
    jp: str,
    fandom_domain: str,
    *,
    web: RateLimitedWebClient,
) -> tuple[TermWebEvidence | None, str]:
    """Single HTTP GET combining MediaWiki `generator=search` + `prop=revisions&rvsection=0` (zero recursion)."""
    if not fandom_domain:
        return None, "skipped"
    api = f"https://{fandom_domain}/api.php"
    data, st = web.get_json(
        api,
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f'"{jp}"',
            "gsrlimit": 3,
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "rvsection": "0",
            "format": "json",
        },
    )
    if st != "ok" or not data:
        return None, st
    pages = ((data.get("query") or {}).get("pages") or {}).values()
    sorted_pages = sorted(
        (pg for pg in pages if isinstance(pg, dict) and pg.get("title")),
        key=lambda pg: (1 if _SKIP_WIKI_TITLE_RE.search(str(pg.get("title") or "")) else 0, int(pg.get("index") or 999)),
    )
    for pg in sorted_pages[:2]:
        title = str(pg.get("title") or "")
        revs = pg.get("revisions") or []
        if not revs:
            continue
        wikitext = ((revs[0].get("slots") or {}).get("main") or {}).get("*") or revs[0].get("*") or ""
        ev = extract_fandom_evidence(jp, title, wikitext, fandom_domain)
        if ev is not None:
            return ev, "ok"
    return None, "ok"


def _batch_lookup_ja_wikipedia(
    jp_terms: Sequence[str],
    *,
    web: RateLimitedWebClient,
) -> tuple[dict[str, TermWebEvidence], str]:
    """Pipe-batched ja.wikipedia `titles=a|b|...` -> EN langlinks (up to 50 terms in 1 single HTTP GET)."""
    out: dict[str, TermWebEvidence] = {}
    if not jp_terms:
        return out, "ok"
    last_st = "ok"
    for i in range(0, len(jp_terms), 50):
        batch = list(jp_terms[i : i + 50])
        data, st = web.get_json(
            JA_WIKI_API,
            {
                "action": "query",
                "format": "json",
                "titles": "|".join(batch),
                "prop": "langlinks",
                "lllang": "en",
                "lllimit": 500,
                "redirects": 1,
            },
        )
        last_st = st
        if st != "ok" or not data:
            break
        qobj = data.get("query") or {}
        # Map redirects/normalizations back to original requested JP term
        norm_map: dict[str, str] = {}
        for item in (qobj.get("normalized") or []):
            if item.get("to") and item.get("from"):
                norm_map[str(item["to"])] = str(item["from"])
        for item in (qobj.get("redirects") or []):
            if item.get("to") and item.get("from"):
                orig = norm_map.get(str(item["from"]), str(item["from"]))
                norm_map[str(item["to"])] = orig
        batch_set = set(batch)
        for pg in (qobj.get("pages") or {}).values():
            if not isinstance(pg, dict) or "missing" in pg:
                continue
            pg_t = str(pg.get("title") or "")
            orig_jp = pg_t if pg_t in batch_set else norm_map.get(pg_t, "")
            if orig_jp not in batch_set:
                continue
            lls = pg.get("langlinks") or []
            if not lls:
                continue
            en_title = str(lls[0].get("*") or "").strip()
            if "(disambiguation)" in en_title.lower() or "曖昧さ回避" in pg_t:
                continue
            en_clean = re.sub(r"\s*\([^)]*\)\s*$", "", en_title).strip()
            if en_clean and not has_japanese(en_clean):
                out[orig_jp] = TermWebEvidence(
                    jp=orig_jp,
                    source="ja_wikipedia",
                    page_title=en_title,
                    url=f"https://en.wikipedia.org/wiki/{en_title.replace(' ', '_')}",
                    official_candidates=[en_clean],
                    snippet=f"Wikipedia JP->EN interlanguage link: {orig_jp} -> {en_title}",
                    exact_jp_match=True,
                    authority="medium",
                )
    return out, last_st


def _batch_lookup_wikidata_by_jawiki(
    jp_terms: Sequence[str],
    *,
    web: RateLimitedWebClient,
) -> tuple[dict[str, TermWebEvidence], str]:
    """Pipe-batched Wikidata `wbgetentities` by jawiki sitelinks (up to 50 terms in 1 single HTTP GET)."""
    out: dict[str, TermWebEvidence] = {}
    if not jp_terms:
        return out, "ok"
    last_st = "ok"
    for i in range(0, len(jp_terms), 50):
        batch = list(jp_terms[i : i + 50])
        batch_norm = {_norm_key(jp): jp for jp in batch}
        data, st = web.get_json(
            WIKIDATA_API,
            {
                "action": "wbgetentities",
                "sites": "jawiki",
                "titles": "|".join(batch),
                "props": "labels|descriptions|sitelinks",
                "languages": "en|ja",
                "format": "json",
            },
        )
        last_st = st
        if st != "ok" or not data:
            break
        for qid, ent in (data.get("entities") or {}).items():
            if not isinstance(ent, dict) or "missing" in ent:
                continue
            ja_sl = str(((ent.get("sitelinks") or {}).get("jawiki") or {}).get("title") or "").strip()
            orig_jp = batch_norm.get(_norm_key(ja_sl))
            if not orig_jp:
                ja_lbl = str(((ent.get("labels") or {}).get("ja") or {}).get("value") or "").strip()
                orig_jp = batch_norm.get(_norm_key(ja_lbl))
            if not orig_jp:
                continue
            label_en = str(((ent.get("labels") or {}).get("en") or {}).get("value") or "").strip()
            desc_en = str(((ent.get("descriptions") or {}).get("en") or {}).get("value") or "").strip()
            if label_en and not has_japanese(label_en):
                out[orig_jp] = TermWebEvidence(
                    jp=orig_jp,
                    source="wikidata",
                    page_title=label_en,
                    url=f"https://www.wikidata.org/wiki/{qid}",
                    official_candidates=[label_en],
                    snippet=f"Wikidata ({qid}): {label_en}" + (f" — {desc_en}" if desc_en else ""),
                    exact_jp_match=True,
                    authority="medium",
                )
    return out, last_st


def lookup_term_online(
    jp: str,
    ctx: SeriesWebContext,
    *,
    timeout_s: float = 5.0,
    web: RateLimitedWebClient | None = None,
) -> TermWebEvidence | None:
    """Single-term lookup helper (Fandom single-call -> JA Wikipedia -> Wikidata). One pass, zero recursion."""
    if not jp or not has_japanese(jp) or len(jp.strip()) < 2:
        return None
    owns = web is None
    client = web if web is not None else RateLimitedWebClient(budget=RequestBudget(max_requests=4, read_timeout_s=timeout_s))
    try:
        if ctx.fandom_domain:
            ev, _ = _lookup_fandom_term_single_call(jp, ctx.fandom_domain, web=client)
            if ev is not None:
                return ev
        if ctx.status == "unlisted_series":
            return None
        w_hits, _ = _batch_lookup_ja_wikipedia([jp], web=client)
        if jp in w_hits:
            return w_hits[jp]
        wd_hits, _ = _batch_lookup_wikidata_by_jawiki([jp], web=client)
        return wd_hits.get(jp)
    finally:
        if owns:
            client.close()


def cross_check_terms_online(
    *,
    terms: Sequence[GlossaryTerm],
    title: str,
    project_name: str = "",
    cache_dir: Path,
    sample_jp_terms: Sequence[str] = (),
    max_terms: int = 10,
    max_requests_per_run: int = 15,
    wall_clock_cap_s: float = 20.0,
    positive_ttl_days: int = 30,
    negative_ttl_days: int = 7,
    mode: str = "auto",
    user_agent: str = DEFAULT_USER_AGENT,
    telemetry: WebTelemetry | None = None,
    transport: TransportFn | None = None,
    timeout_s: float = 5.0,
) -> tuple[SeriesWebContext, dict[str, TermWebEvidence]]:
    """Budgeted, gated, serial-paced online cross-check with versioned positive/negative caching.

    Returns `(series_web_context, {jp: TermWebEvidence})`.
    Never raises on network failures; trips global offline breaker immediately on first connect failure.
    """
    t0 = time.monotonic()
    telem = telemetry if telemetry is not None else WebTelemetry(mode=mode)
    telem.mode = mode
    if mode == "off" or max_terms <= 0 or max_requests_per_run <= 0:
        return SeriesWebContext(series_query="", status="offline"), {}

    candidates = [
        t
        for t in terms
        if not t.locked
        and t.jp
        and len(t.jp) >= 2
        and has_japanese(t.jp)
        and not str(t.source or "").startswith("web:")
    ][:max_terms]
    if not candidates:
        return SeriesWebContext(series_query=""), {}

    host_limits = dict(_DEFAULT_HOST_LIMITS)
    if mode == "aggressive":
        host_limits["__fandom__"] = min(max_requests_per_run, 22)
    budget = RequestBudget(
        max_requests=max_requests_per_run,
        wall_clock_cap_s=wall_clock_cap_s,
        read_timeout_s=timeout_s,
        host_limits=host_limits,
    )
    with RateLimitedWebClient(budget=budget, user_agent=user_agent, telemetry=telem, transport=transport) as web:
        ctx = discover_series_web_context(
            title=title,
            project_name=project_name,
            cache_dir=cache_dir,
            sample_jp_terms=sample_jp_terms or [t.jp for t in candidates[:5]],
            positive_ttl_days=positive_ttl_days,
            negative_ttl_days=negative_ttl_days,
            web=web,
            timeout_s=timeout_s,
        )
        if not ctx.series_query:
            telem.elapsed_s = time.monotonic() - t0
            return ctx, {}

        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{_cache_slug(ctx.series_query)}_terms.json"
        raw_cache = _read_versioned_json(cache_path)
        term_cache: dict[str, Any] = dict(raw_cache.get("entries") or {}) if isinstance(raw_cache, dict) else {}

        now = time.time()
        pos_ttl = max(3600.0, float(positive_ttl_days) * 86400.0)
        neg_ttl = max(3600.0, float(negative_ttl_days) * 86400.0)
        evidence_map: dict[str, TermWebEvidence] = {}
        to_fetch: list[GlossaryTerm] = []

        # 1. Check series bulk-harvested terms (AniList + EN Wiki {{Nihongo}}) — 0 HTTP calls!
        for t in candidates:
            h_info = ctx.harvested_terms.get(t.jp)
            if h_info and h_info.get("en"):
                telem.bulk_harvest_hits += 1
                evidence_map[t.jp] = TermWebEvidence(
                    jp=t.jp,
                    source=str(h_info.get("source") or "bulk_wiki"),
                    page_title=str(h_info.get("page_title") or ctx.title_en or ctx.series_query),
                    official_candidates=[str(h_info["en"])],
                    snippet=f"Series bulk index ({h_info.get('source', 'wiki')}): {t.jp} -> {h_info['en']}",
                    exact_jp_match=True,
                    authority="high",
                )
                continue

            # 2. Check versioned per-term disk cache (both positive & negative TTLs!)
            entry = term_cache.get(t.jp)
            if isinstance(entry, dict):
                age = max(0.0, now - float(entry.get("ts") or 0.0))
                if entry.get("hit") and isinstance(entry.get("evidence"), dict) and age < pos_ttl:
                    ev = TermWebEvidence.from_dict(entry["evidence"])
                    if ev.official_candidates or ev.snippet:
                        telem.cache_hits_pos += 1
                        evidence_map[t.jp] = ev
                        continue
                if not entry.get("hit") and entry.get("fandom_domain") == ctx.fandom_domain and age < neg_ttl:
                    telem.cache_hits_neg += 1
                    telem.record_skip("negative_cache")
                    continue
            to_fetch.append(t)

        # Gate ONLY live network fetches on offline state so bulk-harvested & disk-cached hits still return!
        if ctx.status == "offline" or web.global_offline:
            if to_fetch:
                telem.record_skip("offline", len(to_fetch))
            telem.elapsed_s = time.monotonic() - t0
            return ctx, evidence_map

        # If series is unlisted on AniList/Wikipedia/Fandom, stop in `auto` mode (prevents unscoped global homonym matches!)
        if to_fetch and ctx.status == "unlisted_series" and mode != "aggressive":
            telem.record_skip("unlisted_series", len(to_fetch))
            telem.elapsed_s = time.monotonic() - t0
            return ctx, evidence_map

        cache_dirty = False
        unresolved_after_fandom: list[GlossaryTerm] = []

        # 3. Tier 1: Series Fandom Wiki (serial, 1 generator=search call per term, strictly bounded by RequestBudget)
        if to_fetch and ctx.fandom_domain and not web.global_offline:
            for t in to_fetch:
                if web.global_offline or web.remaining_total() <= 0 or web.remaining_for_host(ctx.fandom_domain) <= 0:
                    telem.record_skip("budget_cap")
                    continue
                ev, st = _lookup_fandom_term_single_call(t.jp, ctx.fandom_domain, web=web)
                if ev is not None:
                    evidence_map[t.jp] = ev
                    term_cache[t.jp] = {"hit": True, "fandom_domain": ctx.fandom_domain, "ts": now, "evidence": asdict(ev)}
                    cache_dirty = True
                elif st == "ok":
                    unresolved_after_fandom.append(t)
        else:
            unresolved_after_fandom = list(to_fetch)

        # 4. Tier 2: Pipe-batched JA Wikipedia (1 GET for up to 50 terms!) & Wikidata (1 GET for up to 50 terms!)
        # Only run when series was identified (or in `aggressive` mode) and budget remains.
        if unresolved_after_fandom and not web.global_offline and web.remaining_total() > 0:
            # Avoid unscoped global lookups on generic person names when no series wiki/Wikipedia matched
            wiki_eligible = [
                t for t in unresolved_after_fandom
                if ctx.status == "ok" or (mode == "aggressive" and t.kind not in ("person",))
            ]
            if wiki_eligible:
                ja_hits, ja_st = _batch_lookup_ja_wikipedia([t.jp for t in wiki_eligible], web=web)
                for jp, ev in ja_hits.items():
                    evidence_map[jp] = ev
                    term_cache[jp] = {"hit": True, "fandom_domain": ctx.fandom_domain, "ts": now, "evidence": asdict(ev)}
                    cache_dirty = True

                still_missing = [t for t in wiki_eligible if t.jp not in evidence_map]
                if still_missing and not web.global_offline and web.remaining_total() > 0:
                    wd_hits, wd_st = _batch_lookup_wikidata_by_jawiki([t.jp for t in still_missing], web=web)
                    for jp, ev in wd_hits.items():
                        evidence_map[jp] = ev
                        term_cache[jp] = {"hit": True, "fandom_domain": ctx.fandom_domain, "ts": now, "evidence": asdict(ev)}
                        cache_dirty = True
                else:
                    wd_st = "skipped"

                # Write negative cache entries ONLY when every enabled Tier 2 source completed online (never when Wikidata was skipped by budget!)
                if (
                    web.had_any_online_response
                    and not web.global_offline
                    and ja_st == "ok"
                    and (not still_missing or wd_st == "ok")
                ):
                    for t in wiki_eligible:
                        if t.jp not in evidence_map:
                            term_cache[t.jp] = {"hit": False, "fandom_domain": ctx.fandom_domain, "ts": now}
                            cache_dirty = True
        elif unresolved_after_fandom and ctx.fandom_domain and web.had_any_online_response and not web.global_offline:
            # Fandom was checked online and missed, and Tier 2 had no budget — only negative-cache if fandom was authoritative
            pass

        if cache_dirty:
            try:
                _atomic_write_json(
                    cache_path,
                    {
                        "series_query": ctx.series_query,
                        "fandom_domain": ctx.fandom_domain,
                        "updated_at": now,
                        "entries": term_cache,
                    },
                )
            except Exception as exc:
                log.debug("Failed to write term cache %s: %s", cache_path.name, exc)

    telem.elapsed_s = time.monotonic() - t0
    return ctx, evidence_map
