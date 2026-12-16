"""Per-review text preprocessing.

Design notes:
- Unicode-friendly: regexes keep Devanagari and other non-ASCII letters, so
  mixed English / Indian-English / Hindi-script reviews survive cleaning.
- The preprocessor never invents or rewrites review content; it only removes
  noise (HTML, URLs, mentions, control characters) and normalises spacing.
"""

from __future__ import annotations

import re
import unicodedata

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_HTML_ENTITY_PATTERN = re.compile(r"&[a-zA-Z]+;|&#\d+;")
_MENTION_PATTERN = re.compile(r"@\w+")
_CONTROL_CHAR_PATTERN = re.compile(r"[\u0000-\u0008\u000b-\u001f\u007f]")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_REPEATED_PUNCT_PATTERN = re.compile(r"([!?.,])\1{2,}")
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols and pictographs
    "\U0001F680-\U0001F6FF"  # transport and map symbols
    "\U0001F900-\U0001F9FF"  # supplemental symbols
    "\u2600-\u26FF"          # misc symbols
    "\u2700-\u27BF"          # dingbats
    "]+",
    flags=re.UNICODE,
)

_CONTRACTIONS = {
    "won't": "will not",
    "can't": "cannot",
    "n't": " not",
    "'re": " are",
    "'ve": " have",
    "'ll": " will",
    "'d": " would",
    "'m": " am",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
}


def normalize_unicode(text: str) -> str:
    """Apply NFKC normalisation so look-alike codepoints become canonical ones."""
    return unicodedata.normalize("NFKC", text)


def strip_html(text: str) -> str:
    """Remove HTML tags and common entities (e.g. ``<br/>``, ``&amp;``)."""
    text = _HTML_TAG_PATTERN.sub(" ", text)
    return _HTML_ENTITY_PATTERN.sub(" ", text)


def remove_urls(text: str) -> str:
    """Remove http(s)/www URLs, which carry no sentiment signal for BERT."""
    return _URL_PATTERN.sub(" ", text)


def remove_mentions(text: str) -> str:
    """Remove @mentions (social-media style review text)."""
    return _MENTION_PATTERN.sub(" ", text)


def remove_emoji(text: str) -> str:
    """Strip emoji and pictographs; sentiment is expected to be in the words."""
    return _EMOJI_PATTERN.sub(" ", text)


def expand_contractions(text: str) -> str:
    """Expand a small set of English contractions to their full forms."""
    lowered = text.lower()
    for contraction, expansion in sorted(_CONTRACTIONS.items(), key=lambda kv: -len(kv[0])):
        if contraction in lowered:
            text = re.sub(re.escape(contraction), expansion, text, flags=re.IGNORECASE)
    return text


def squeeze_repeated_punctuation(text: str) -> str:
    """Reduce runs of 3+ identical punctuation marks to two (``so bad!!!`` -> ``so bad!!``)."""
    return _REPEATED_PUNCT_PATTERN.sub(r"\1\1", text)


def collapse_whitespace(text: str) -> str:
    """Collapse internal whitespace runs and trim the ends."""
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def clean_text(text: str, options: dict | None = None) -> str:
    """Run the cleaning steps selected in ``options`` over a single review.

    Args:
        text: raw review text.
        options: cleaning flags from config/config.yaml; any missing flag
            defaults to the behaviour documented in the config file.
    """
    options = options or {}
    if not isinstance(text, str):
        return ""

    text = normalize_unicode(text)

    if options.get("strip_html", True):
        text = strip_html(text)
    if options.get("remove_urls", True):
        text = remove_urls(text)
    if options.get("remove_mentions", True):
        text = remove_mentions(text)
    if options.get("remove_emoji", True):
        text = remove_emoji(text)
    if options.get("expand_contractions", True):
        text = expand_contractions(text)
    text = _CONTROL_CHAR_PATTERN.sub(" ", text)
    if options.get("squeeze_repeated_punctuation", True):
        text = squeeze_repeated_punctuation(text)
    if options.get("collapse_whitespace", True):
        text = collapse_whitespace(text)
    if options.get("lowercase", False):
        text = text.lower()
    return text


def preprocess_text(text: str, options: dict | None = None) -> str:
    """Public preprocessing entry point kept for API/inference symmetry."""
    return clean_text(text, options)
