from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from forge.research.models import ResearchQuery, ResearchSource

KNOWN_OFFICIAL_DOC_PATTERNS = [
    re.compile(r"^docs?\.", re.IGNORECASE),
    re.compile(r"\.readthedocs\.io$", re.IGNORECASE),
    re.compile(r"\.github\.io$", re.IGNORECASE),
    re.compile(r"(?:^|\.)(python\.org|pydantic\.dev|tiangolo\.com|pytest\.org|djangoproject\.com|react\.dev|vuejs\.org|angular\.dev)$", re.IGNORECASE),
]

_VERSION_PATTERN = re.compile(r"\b(?:version\s+|v)(\d+(?:\.\d+){0,2})\b", re.I)
_NAMED_VERSION_PATTERN = re.compile(r"\b[a-z][a-z0-9_.-]*\s+v?(\d+(?:\.\d+){0,2})\b", re.I)

IGNORED_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "ref",
    "fbclid",
    "gclid",
    "api_key",
    "apikey",
    "access_token",
    "token",
    "secret",
    "auth",
    "password",
    "key",
}


def classify_version(source: ResearchSource, query: ResearchQuery) -> None:
    """Assess explicit version evidence without inferring compatibility."""
    requested = _requested_version(query)
    source.requested_version = requested
    path = urlsplit(source.canonical_url).path
    source.version_unpinned = bool(re.search(r"(?:^|/)(?:latest|stable|current)(?:/|$)", path, re.I))
    candidates = [(m.group(1), "URL path: " + m.group(1))
                  for m in re.finditer(r"(?:^|/)(v\d+(?:\.\d+){0,2})(?=/|$)", path, re.I)]
    for label, value in (("Title", source.page_title), ("Retrieved text", source.extracted_text)):
        for pattern in (_VERSION_PATTERN, _NAMED_VERSION_PATTERN):
            candidates.extend((m.group(1), f"{label}: {m.group(0)}") for m in pattern.finditer(value))
    versions = {v.lower().lstrip("v") for v, _ in candidates}
    source.detected_version = next(iter(versions)) if len(versions) == 1 else None
    source.version_evidence = candidates[0][1] if source.detected_version else None
    source.version_status = "unversioned" if source.version_unpinned and not versions else "unknown"
    source.version_relevance = "unknown"
    if not requested:
        return
    if source.detected_version:
        actual, expected = source.detected_version.split("."), requested.split(".")
        # A broad source label (for example v2) cannot establish behavior for
        # the more specific requested release (for example 2.3).
        if len(actual) < len(expected):
            source.version_relevance = _feature_relevance(source, query, requested)
            return
        if actual[:len(expected)] == expected:
            source.version_status = "match"
            source.version_relevance = "version_specific"
        else:
            source.version_status = "mismatch"
            source.version_relevance = "version_mismatch"
        return
    source.version_relevance = _feature_relevance(source, query, requested)


def _requested_version(query: ResearchQuery) -> str | None:
    supplied = query.version or ""
    if not supplied:
        match = _VERSION_PATTERN.search(query.query)
        supplied = match.group(1) if match else ""
    value = supplied.strip().lower().removeprefix("v")
    return value if re.fullmatch(r"\d+(?:\.\d+){0,2}", value) else None


def _stem(token: str) -> str:
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    return token[:-1] if token.endswith("s") and len(token) > 3 else token


def _feature_relevance(source: ResearchSource, query: ResearchQuery, requested: str) -> str:
    terms = [_stem(term) for term in extract_keywords(query.query)
             if term not in {requested, "version"} and not re.fullmatch(r"v?\d+(?:\.\d+){0,2}", term)]
    if not terms:
        return "unknown"
    framework = [_stem(term) for term in extract_keywords(query.package or "")]
    if not framework:
        ordered_terms = [_stem(term.lower().strip("._-")) for term in re.findall(r"[a-zA-Z0-9_.-]+", query.query)]
        framework = next((term for term in ordered_terms if term in terms), terms[0])
        framework = [framework]
    features = [term for term in terms if term not in framework]
    text = {_stem(term.lower()) for term in re.findall(r"[a-zA-Z0-9_-]+", f"{source.page_title} {source.extracted_text}")}
    if not any(term in text for term in features):
        return "unknown"
    return "feature_relevant" if any(term in text for term in framework) else "general_background"


def normalize_url(url: str) -> str:
    """Normalize URL by lowercasing scheme and host, stripping tracking params and fragment."""
    parsed = urlsplit(url.strip())
    # Filter tracking params
    filtered_params = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in IGNORED_QUERY_PARAMS
    ]
    new_query = urlencode(filtered_params)
    path = parsed.path.rstrip("/") if parsed.path != "/" else "/"
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, new_query, ""))


def classify_source_type(domain: str, url: str) -> str:
    """Determine source type deterministically based on domain and URL hierarchy."""
    domain_lower = domain.lower()
    if any(p.search(domain_lower) for p in KNOWN_OFFICIAL_DOC_PATTERNS):
        return "official_doc"
    if any(domain_lower == d or domain_lower.endswith("." + d) for d in ("github.com", "gitlab.com")):
        return "repository"
    if any(k in domain_lower for k in ["stackoverflow.com", "reddit.com", "medium.com", "dev.to"]):
        return "community"
    if "/doc" in url.lower() or "/api" in url.lower() or "/guide" in url.lower() or "/reference" in url.lower():
        return "documentation"
    return "web"


def extract_keywords(text: str) -> list[str]:
    """Extract lowercased search terms ignoring common punctuation and short stop words."""
    tokens = re.findall(r"[a-zA-Z0-9_\-\.]+", text)
    stop_words = {
        "a", "an", "the", "in", "on", "at", "to", "for", "with", "from",
        "by", "and", "or", "is", "are", "was", "were", "be", "been", "how",
        "what", "why", "when", "which", "who", "does", "do", "did", "can",
    }
    keywords: list[str] = []
    for t in tokens:
        clean = t.strip("._-").lower()
        if len(clean) >= 2 and clean not in stop_words:
            keywords.append(clean)
    return sorted(set(keywords))


def compute_ranking_signals(source: ResearchSource, query: ResearchQuery) -> dict[str, float]:
    """Calculate deterministic, explainable scoring signals for a research source."""
    signals: dict[str, float] = {}
    keywords = extract_keywords(query.query)

    title_lower = source.page_title.lower()
    url_lower = source.canonical_url.lower()
    text_lower = source.extracted_text.lower()

    # 1. Title keyword matches
    title_hits = sum(1 for kw in keywords if kw in title_lower)
    if title_hits > 0:
        signals["title_relevance"] = round((title_hits / max(1, len(keywords))) * 30.0, 2)

    # 2. Heading keyword matches
    heading_hits = 0
    # Check headings directly from text lines starting with #
    heading_lines = [line.lower() for line in source.extracted_text.splitlines() if line.startswith("#")]
    heading_text = " ".join(heading_lines)
    for kw in keywords:
        if kw in heading_text:
            heading_hits += 1
    if heading_hits > 0:
        signals["heading_relevance"] = round((heading_hits / max(1, len(keywords))) * 25.0, 2)

    # 3. Content keyword coverage
    content_hits = sum(1 for kw in keywords if kw in text_lower)
    if content_hits > 0:
        signals["content_relevance"] = round((content_hits / max(1, len(keywords))) * 20.0, 2)

    # 4. Domain restriction match or preference
    if query.domain_restrictions:
        if any(source.domain.lower() == d or source.domain.lower().endswith("." + d) for d in query.domain_restrictions):
            signals["domain_preference"] = 25.0
    elif any(p.search(source.domain) for p in KNOWN_OFFICIAL_DOC_PATTERNS):
        signals["official_doc_preference"] = 15.0

    # 5. Source type weighting
    if source.source_type == "official_doc":
        signals["source_type_weight"] = 15.0
    elif source.source_type == "documentation":
        signals["source_type_weight"] = 10.0
    elif source.source_type == "repository":
        signals["source_type_weight"] = 5.0

    # 6. Apply version quality only when a version was explicitly requested.
    if source.version_relevance == "version_specific":
        signals["version_match"] = 35.0
    elif source.version_relevance == "general_background":
        signals["general_background"] = -10.0
    elif source.version_relevance == "version_mismatch":
        signals["version_mismatch"] = -35.0

    # 7. Search rank reciprocal signal
    if source.search_rank and source.search_rank > 0:
        signals["search_engine_rank"] = round(10.0 / source.search_rank, 2)

    return signals


def rank_and_deduplicate_sources(
    sources: list[ResearchSource],
    query: ResearchQuery,
) -> list[ResearchSource]:
    """Deduplicate sources by canonical URL and content hash, score them, and sort deterministically."""
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    deduped: list[ResearchSource] = []

    for src in sorted(sources, key=lambda source: source.retrieval_status != "success"):
        classify_version(src, query)
        norm_canonical = normalize_url(src.canonical_url or src.original_url)
        norm_orig = normalize_url(src.original_url)

        if norm_canonical in seen_urls or norm_orig in seen_urls:
            continue

        if src.content_hash and src.content_hash in seen_hashes:
            continue

        seen_urls.add(norm_canonical)
        seen_urls.add(norm_orig)
        if src.content_hash:
            seen_hashes.add(src.content_hash)

        # Classify source type if not already set
        if not src.source_type or src.source_type == "web":
            src.source_type = classify_source_type(src.domain, src.canonical_url)

        # Compute explainable signals
        signals = compute_ranking_signals(src, query)
        total_score = round(sum(signals.values()), 2)
        src.ranking_signals = signals
        src.relevance_score = total_score

        deduped.append(src)

    # Deterministic sort: descending score, ascending search_rank, ascending canonical_url
    deduped.sort(
        key=lambda s: (
            -s.relevance_score,
            s.search_rank if s.search_rank is not None else 999,
            s.canonical_url,
        )
    )

    return deduped[:query.limit]
