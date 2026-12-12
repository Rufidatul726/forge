from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from forge.research.models import ResearchQuery, ResearchSource, has_verified_content

KNOWN_OFFICIAL_DOC_PATTERNS = [
    re.compile(r"^docs?\.", re.IGNORECASE),
    re.compile(r"\.readthedocs\.io$", re.IGNORECASE),
    re.compile(r"\.github\.io$", re.IGNORECASE),
    re.compile(r"(?:^|\.)(python\.org|pydantic\.dev|tiangolo\.com|pytest\.org|djangoproject\.com|react\.dev|vuejs\.org|angular\.dev)$", re.IGNORECASE),
]

_VERSION_PATTERN = re.compile(r"\b(?:version\s+|v)(\d+(?:\.\d+){0,2})\b", re.I)
_NAMED_VERSION_PATTERN = re.compile(r"\b[a-z][a-z0-9_.-]*\s+v?(\d+(?:\.\d+){0,2})\b", re.I)
_URL_VERSION_PATTERN = re.compile(r"(?:^|/)(v\d+(?:\.\d+){0,2})(?=/|$)", re.I)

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
    """Assess version evidence in the part of a page that discusses the feature.

    A version elsewhere on a page is deliberately not enough to assert that the
    requested feature is version-specific.  This remains a retrieval-evidence
    label, not a compatibility claim.
    """
    requested = _requested_version(query)
    source.requested_version = requested
    path = urlsplit(source.canonical_url).path
    source.version_unpinned = bool(re.search(r"(?:^|/)(?:latest|stable|current)(?:/|$)", path, re.I))
    # URL/title version labels remain metadata assessments for backwards
    # compatibility. They are never content or feature-context evidence unless
    # the source has verified retrieved text.
    metadata_only = source.evidence_basis == "metadata_only" or source.retrieval_status != "success"
    all_candidates = _version_mentions(source.page_title, "Title")
    all_candidates.extend((m.group(1).lstrip("v"), f"URL path: {m.group(1)}") for m in _URL_VERSION_PATTERN.finditer(path))
    if not metadata_only:
        all_candidates.extend(_version_mentions(source.extracted_text, "Retrieved text"))
    all_versions = {version for version, _ in all_candidates}
    source.detected_version = next(iter(all_versions)) if len(all_versions) == 1 else None
    source.version_evidence = all_candidates[0][1] if source.detected_version else None
    source.version_status = "unversioned" if source.version_unpinned and not all_versions else "unknown"
    source.version_relevance = "unknown"
    if not requested:
        return

    fallback_relevance = _feature_relevance(source, query, requested)
    # Search titles/URLs are useful metadata, but cannot prove version
    # compatibility or constitute inspected-document evidence.
    if metadata_only:
        source.version_status = "unknown"
        source.version_relevance = fallback_relevance
        if source.version_evidence:
            source.version_evidence = f"Metadata only: {source.version_evidence}"
        return
    feature_terms = _feature_terms(query, requested)
    relevant = _contextual_version_mentions(source, feature_terms)
    # A versioned documentation path supports a feature-relevant page, but it
    # cannot overrule a section that explicitly describes another version.
    if fallback_relevance == "feature_relevant":
        relevant.extend((m.group(1).lstrip("v"), f"URL path: {m.group(1)}") for m in _URL_VERSION_PATTERN.finditer(path))

    relevant_versions = {version for version, _ in relevant}
    matches = [(version, evidence) for version, evidence in relevant if _version_matches(version, requested)]
    mismatches = [(version, evidence) for version, evidence in relevant if _is_specific_mismatch(version, requested)]

    if matches and mismatches:
        source.detected_version = None
        source.version_status = "unknown"
        source.version_relevance = "unknown"
        source.version_evidence = "Conflicting feature-context version evidence"
    elif matches:
        version, evidence = matches[0]
        source.detected_version = version
        source.version_status = "match"
        source.version_relevance = "version_specific"
        source.version_evidence = evidence
    elif mismatches:
        version, evidence = mismatches[0]
        source.detected_version = version
        source.version_status = "mismatch"
        source.version_relevance = "version_mismatch"
        source.version_evidence = evidence
    else:
        source.version_relevance = fallback_relevance
        # Retain old, useful behaviour for simple version-labelled documents,
        # while refusing an arbitrary choice when a page has several versions.
        if len(all_versions) == 1 and fallback_relevance != "unknown":
            version, evidence = all_candidates[0]
            source.detected_version = version
            source.version_evidence = evidence
        if (not feature_terms or relevant_versions) and source.detected_version and _version_matches(source.detected_version, requested):
            source.version_status = "match"
        elif (not feature_terms or relevant_versions) and source.detected_version and _is_specific_mismatch(source.detected_version, requested):
            source.version_status = "mismatch"
        elif len(all_versions) > 1:
            source.detected_version = None
            source.version_evidence = None
        if not all_versions and source.version_unpinned:
            source.version_status = "unversioned"


def _version_mentions(value: str, label: str) -> list[tuple[str, str]]:
    mentions: list[tuple[str, str]] = []
    for pattern in (_VERSION_PATTERN, _NAMED_VERSION_PATTERN):
        for match in pattern.finditer(value):
            # A runtime/dependency version is not framework evidence merely
            # because it occurs near a feature discussion.
            prefix = value[max(0, match.start() - 24):match.start()]
            if re.search(r"\b(?:python|node(?:\.js)?|django|npm)\s+$", prefix, re.I):
                continue
            # An introduction or minimum version is historical feature
            # metadata, not a label for the version of the entire page.
            sentence_start = max(value.rfind("\n", 0, match.start()), value.rfind(". ", 0, match.start())) + 1
            context = value[sentence_start:match.start()].lower()
            if re.search(r"\b(?:added support|introduced|since|at least|minimum|starting (?:with|in))\b", context) or re.match(r"(?:least|since|minimum)\s", match.group(0), re.I):
                continue
            mentions.append((match.group(1).lower().lstrip("v"), f"{label}: {match.group(0)}"))
    return mentions


def _feature_terms(query: ResearchQuery, requested: str) -> list[str]:
    terms = [_stem(term) for term in extract_keywords(query.query)
             if term not in {requested, "version"} and not re.fullmatch(r"v?\d+(?:\.\d+){0,2}", term)]
    package_terms = [_stem(term) for term in extract_keywords(query.package or "")]
    # With no explicit package, the first query term is the same conservative
    # framework heuristic used by _feature_relevance. Do not let that framework
    # name alone make an unrelated release-note mention feature-specific.
    ordered_terms = [
        _stem(token.lower().strip("._-"))
        for token in re.findall(r"[a-zA-Z0-9_.-]+", query.query)
        if token.lower().strip("._-") not in {requested, "version"}
        and not re.fullmatch(r"v?\d+(?:\.\d+){0,2}", token.lower().strip("._-"))
    ]
    framework_terms = set(package_terms or ordered_terms[:1])
    return sorted(set(term for term in terms if term not in framework_terms))


def _contains_feature(value: str, terms: list[str]) -> bool:
    tokens = {_stem(token.lower()) for token in re.findall(r"[a-zA-Z0-9_-]+", value)}
    # One feature word (for example "dependency") is enough for a local
    # window; framework/topic terms provide the surrounding query context.
    return bool(tokens.intersection(terms))


def _contextual_version_mentions(source: ResearchSource, feature_terms: list[str]) -> list[tuple[str, str]]:
    if not feature_terms:
        return []
    candidates: list[tuple[str, str]] = []
    if _contains_feature(source.page_title, feature_terms):
        candidates.extend(_version_mentions(source.page_title, "Title"))

    # Markdown headings delimit sections in the extracted representation. A
    # heading's version is evidence for its following feature-bearing section.
    lines = source.extracted_text.splitlines()
    for index, line in enumerate(lines):
        if not re.match(r"^\s*#{1,6}\s+", line):
            continue
        end = next((offset for offset in range(index + 1, len(lines)) if re.match(r"^\s*#{1,6}\s+", lines[offset])), len(lines))
        section = "\n".join(lines[index:end])
        if _contains_feature(section, feature_terms):
            candidates.extend(_version_mentions(section, "Section heading"))

    # Finally inspect bounded windows around feature terms. This prevents an
    # unrelated changelog entry elsewhere in a long document from deciding it.
    text = source.extracted_text
    lowered = text.lower()
    for term in feature_terms:
        start = 0
        while True:
            position = lowered.find(term.lower(), start)
            if position < 0:
                break
            paragraph_start = text.rfind("\n\n", 0, position) + 2
            paragraph_end = text.find("\n\n", position)
            if paragraph_end < 0:
                paragraph_end = len(text)
            window = text[paragraph_start:paragraph_end]
            candidates.extend(_version_mentions(window, "Feature context"))
            start = position + len(term)
    return candidates


def _version_matches(actual: str, expected: str) -> bool:
    actual_parts, expected_parts = actual.split("."), expected.split(".")
    return len(actual_parts) >= len(expected_parts) and actual_parts[:len(expected_parts)] == expected_parts


def _is_specific_mismatch(actual: str, expected: str) -> bool:
    # A broad label such as v2 does not contradict requested version 2.3.
    return len(actual.split(".")) >= len(expected.split(".")) and not _version_matches(actual, expected)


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
    content = source.extracted_text if has_verified_content(source) else ""
    text = {_stem(term.lower()) for term in re.findall(r"[a-zA-Z0-9_-]+", f"{source.page_title} {content}")}
    if not any(term in text for term in features):
        return "unknown"
    return "feature_relevant" if any(term in text for term in framework) else "general_background"


def normalize_url(url: str) -> str:
    """Return a conservative comparison key, or ``""`` for an invalid URL.

    This only removes known tracking parameters and fragments.  Remaining
    query pairs are sorted so their order does not create a false mismatch;
    host/path changes are never collapsed into a match.
    """
    try:
        parsed = urlsplit(url.strip())
        hostname = parsed.hostname
    except (TypeError, ValueError):
        return ""
    if parsed.scheme.lower() not in {"http", "https"} or not hostname or parsed.username or parsed.password:
        return ""
    # Filter tracking params
    filtered_params = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in IGNORED_QUERY_PARAMS
    ]
    new_query = urlencode(sorted(filtered_params))
    path = parsed.path.rstrip("/") if parsed.path != "/" else "/"
    try:
        host = hostname.encode("idna").decode("ascii").lower()
        port = parsed.port
    except (UnicodeError, ValueError):
        return ""
    netloc = host if port is None else f"{host}:{port}"
    return urlunsplit((parsed.scheme.lower(), netloc, path, new_query, ""))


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

    # Metadata-only hits retain title/domain/rank signals, but cannot earn
    # relevance from headings or extracted content that was never available.
    if not has_verified_content(source):
        if source.search_rank and source.search_rank > 0:
            signals["search_engine_rank"] = round(10.0 / source.search_rank, 2)
        return signals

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
    seen_families: set[str] = set()
    deduped: list[ResearchSource] = []

    for src in sorted(sources, key=lambda source: source.retrieval_status != "success"):
        classify_version(src, query)
        norm_canonical = normalize_url(src.canonical_url or src.original_url)
        norm_orig = normalize_url(src.original_url)
        family = _documentation_family_key(norm_canonical)

        if norm_canonical in seen_urls or norm_orig in seen_urls or (family is not None and family in seen_families):
            continue

        if src.content_hash and src.content_hash in seen_hashes:
            continue

        seen_urls.add(norm_canonical)
        seen_urls.add(norm_orig)
        if family is not None:
            seen_families.add(family)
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

    # Retrieved evidence precedes metadata-only results. This is provenance
    # ordering rather than an arbitrary score penalty.
    deduped.sort(
        key=lambda s: (
            0 if s.evidence_basis == "content_verified" and s.retrieval_status == "success" else 1,
            -s.relevance_score,
            s.search_rank if s.search_rank is not None else 999,
            s.canonical_url,
        )
    )

    return deduped[:query.limit]


def _documentation_family_key(url: str) -> str | None:
    """Collapse known FastAPI translated mirrors into one official page.

    This is deliberately narrow: different hosts and unrelated pages remain
    available as independent corroboration.  FastAPI publishes translations
    below a two-letter leading path segment, while the English canonical page
    has no such segment.
    """
    parsed = urlsplit(url)
    if parsed.netloc.casefold() != "fastapi.tiangolo.com":
        return None
    segments = [segment for segment in parsed.path.split("/") if segment]
    if segments and re.fullmatch(r"[a-z]{2}", segments[0], re.I):
        segments = segments[1:]
    return f"fastapi.tiangolo.com/{'/'.join(segments).casefold()}"
