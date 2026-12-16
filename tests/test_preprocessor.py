"""Tests for src.data.text_preprocessor."""

from __future__ import annotations

from src.data.text_preprocessor import (
    clean_text,
    collapse_whitespace,
    expand_contractions,
    remove_mentions,
    remove_urls,
    squeeze_repeated_punctuation,
    strip_html,
)


def test_remove_urls_handles_http_and_www():
    cleaned = remove_urls("see https://example.com/a and www.shop.in now")
    assert "example.com" not in cleaned
    assert "www.shop.in" not in cleaned
    assert {"see", "and", "now"} <= set(cleaned.split())


def test_strip_html_removes_tags_and_entities():
    cleaned = strip_html("<p>Good <b>phone</b></p> &amp; fast")
    assert "<" not in cleaned and ">" not in cleaned
    assert "&amp;" not in cleaned
    assert {"Good", "phone", "fast"} <= set(cleaned.split())


def test_remove_mentions_removes_handles():
    cleaned = remove_mentions("thanks @seller_dev for quick delivery")
    assert "@" not in cleaned
    assert "seller_dev" not in cleaned
    assert {"thanks", "for", "quick", "delivery"} <= set(cleaned.split())


def test_collapse_whitespace_trims_and_squashes_runs():
    assert collapse_whitespace("  too   much \n\t space ") == "too much space"


def test_squeeze_repeated_punctuation_limits_runs():
    cleaned = squeeze_repeated_punctuation("bad!!! wow....")
    assert "bad!!" in cleaned
    assert "bad!!!" not in cleaned
    assert "wow.." in cleaned


def test_expand_contractions():
    cleaned = expand_contractions("It's good and I won't return it")
    assert cleaned.lower() == "it is good and i will not return it"


def test_clean_text_end_to_end():
    raw = "<br/> Delivered fast!!! visit https://bit.ly/x 🙂 @seller "
    cleaned = clean_text(raw)
    assert "<" not in cleaned
    assert "https" not in cleaned
    assert "@" not in cleaned
    assert "\U0001F642" not in cleaned
    assert cleaned == cleaned.strip()


def test_clean_text_preserves_devanagari_and_hinglish():
    raw = "Product अच्छा hai, quality bahut accha"
    cleaned = clean_text(raw)
    assert "अच्छा" in cleaned
    assert "bahut accha" in cleaned


def test_clean_text_handles_non_string_input():
    assert clean_text(None) == ""


def test_clean_text_respects_lowercase_option():
    assert clean_text("Good PRODUCT", {"lowercase": True}) == "good product"
    assert clean_text("Good PRODUCT", {"lowercase": False}) == "Good PRODUCT"
