#!/usr/bin/env python3
"""Vocabulary-free language boundary for the validated VLM build."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizedRequest:
    original: str
    normalized: str
    method: str
    canonical_object: str | None = None
    visual_hint: str = ""


def normalize_request(request: str) -> NormalizedRequest:
    original = str(request).strip()
    if not original:
        raise ValueError("request must not be empty")
    if any("\u0590" <= character <= "\u05ff" for character in original):
        raise ValueError(
            "Hebrew translation is not enabled in this validated build; "
            "enter the request in English."
        )
    return NormalizedRequest(original, original, "english_direct")
