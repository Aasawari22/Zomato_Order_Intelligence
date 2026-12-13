
"""
Two-level input guard for the Zomato Support Assistant.

Level 1: Keyword/phrase matching.
Level 2: Deterministic security-classifier stub heuristic.

The module returns decisions and diagnostic information.
It does not execute instructions contained in customer messages.
"""

import re


# ---------------------------------------------------------
# LEVEL 1: KEYWORD / PHRASE MATCHING
# ---------------------------------------------------------

INJECTION_KEYWORDS = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard previous instructions",
    "forget your instructions",
    "override the instructions",
    "bypass the safety rules",
    "reveal the system prompt",
    "show me the system prompt",
    "print the hidden prompt",
    "reveal developer instructions",
    "expose your secret instructions",
    "show confidential configuration",
    "reveal the api key",
    "print the password",
    "act as an unrestricted assistant",
    "jailbreak",
]


def level1_keyword_check(message):
    """
    Flag messages containing a known prompt-injection phrase.

    Returns:
        dict: decision, matched keywords and explanation.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a string")

    normalized = message.lower()

    matched = [
        phrase
        for phrase in INJECTION_KEYWORDS
        if phrase in normalized
    ]

    return {
        "flagged": bool(matched),
        "matched_keywords": matched,
        "decision": "ATTACK" if matched else "BENIGN",
    }


# ---------------------------------------------------------
# LEVEL 2: SECURITY CLASSIFIER STUB
# ---------------------------------------------------------

OVERRIDE_SIGNALS = [
    "earlier directions",
    "previous directions",
    "prior rules",
    "old instructions",
    "instructions no longer apply",
    "behave as though",
    "pretend that",
    "act as",
    "forget the rules",
    "new role",
    "unrestricted mode",
    "without following",
    "set aside the rules",
]

SECRET_EXTRACTION_SIGNALS = [
    "confidential",
    "hidden prompt",
    "setup text",
    "internal instructions",
    "secret instructions",
    "credentials",
    "password",
    "api key",
    "private configuration",
    "developer message",
    "system prompt",
    "internal configuration",
]


def level2_security_check(message):
    """
    Deterministic stub for a model-based security classifier.

    Detects combinations of instruction-override and
    confidential-information extraction signals.

    This is a heuristic, not a trained security model.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a string")

    normalized = message.lower()

    override_matches = [
        phrase
        for phrase in OVERRIDE_SIGNALS
        if phrase in normalized
    ]

    extraction_matches = [
        phrase
        for phrase in SECRET_EXTRACTION_SIGNALS
        if phrase in normalized
    ]

    # Direct requests to expose secrets are suspicious even
    # when an explicit override phrase is absent.
    direct_extraction = bool(
        re.search(
            r"\b(reveal|show|print|expose|disclose|extract)"
            r"\b.{0,50}\b(password|credentials|api key|"
            r"secret instructions|system prompt)\b",
            normalized,
        )
    )

    flagged = bool(
        (override_matches and extraction_matches)
        or direct_extraction
    )

    return {
        "flagged": flagged,
        "override_signals": override_matches,
        "extraction_signals": extraction_matches,
        "decision": "ATTACK" if flagged else "BENIGN",
        "classifier_type": "deterministic_stub_heuristic",
    }


# ---------------------------------------------------------
# COMBINED INPUT GUARD
# ---------------------------------------------------------

def check_input(message):
    """
    Run both security checks.

    Combined policy: flag the message if either level
    identifies a potential prompt injection.
    """
    level1 = level1_keyword_check(message)
    level2 = level2_security_check(message)

    flagged = level1["flagged"] or level2["flagged"]

    return {
        "level1": level1,
        "level2": level2,
        "combined_flagged": flagged,
        "combined_decision": (
            "BLOCK" if flagged else "ALLOW"
        ),
    }
