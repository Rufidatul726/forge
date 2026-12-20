"""Validation for model identifiers.

A model name reaches provider URLs (Gemini puts it in the request path) as
well as request bodies, and clients choose it per request. One rule applies
everywhere a name enters the system: configuration, the HTTP API and the
provider-neutral request model.
"""

import re

MAX_MODEL_NAME_LENGTH = 255

# Letters, digits and the separators real model IDs use: "qwen2.5-coder:7b",
# "vendor/model:free", "hf.co/user/model:Q4_K_M", "gemini-3.1-flash-lite".
# A leading "~" is allowed for provider aliases. Characters that could change
# a URL's meaning ("?", "#", "%", "\\", whitespace, "@") are rejected.
_MODEL_NAME_PATTERN = re.compile(r"~?[A-Za-z0-9][A-Za-z0-9._:/-]*")


def validate_model_name(value: str) -> str:
    """Return the stripped model name, or raise ValueError if it is unsafe."""
    value = value.strip()
    if not value or len(value) > MAX_MODEL_NAME_LENGTH:
        raise ValueError(f"Model name must contain 1-{MAX_MODEL_NAME_LENGTH} characters")
    if not _MODEL_NAME_PATTERN.fullmatch(value):
        raise ValueError("Model name contains unsupported characters")
    # "/" is legitimate ("vendor/model"), but dot segments and empty segments
    # would let a name walk out of the provider's model path.
    if any(segment in {"", ".", ".."} for segment in value.removeprefix("~").split("/")):
        raise ValueError("Model name must not contain empty, '.' or '..' path segments")
    return value
