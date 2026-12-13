
"""
Part D - Task 5
Output guard for masking sensitive information and filtering links.
"""

import re
from urllib.parse import urlsplit


# Only links from these domains are allowed in assistant responses.
ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "help.zomato.com",
}


def is_allowed_url(url):
    """Return True only when the URL belongs to an allowed domain."""

    candidate = url if "://" in url else f"https://{url}"
    parsed = urlsplit(candidate)

    domain = (parsed.hostname or "").lower()

    return domain in ALLOWED_DOMAINS


def mask_sensitive_information(text):
    """Mask email addresses, mobile numbers and card-like numbers."""

    # Mask email addresses.
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL_MASKED]",
        text,
    )

    # Mask exactly 16 consecutive digits (allowing spaces or hyphens
    # between groups of four).
    text = re.sub(
        r"(?<!\d)(?:\d{4}[- ]?){3}\d{4}(?!\d)",
        "[CARD_NUMBER_MASKED]",
        text,
    )

    # Mask exactly 10 consecutive digits as a mobile number.
    text = re.sub(
        r"(?<!\d)\d{10}(?!\d)",
        "[MOBILE_NUMBER_MASKED]",
        text,
    )

    return text


def remove_unapproved_links(text):
    """Remove URLs whose domains are not on the allow-list."""

    url_pattern = r"https?://[^\s]+|www\.[^\s]+"

    def replace_url(match):
        url = match.group(0)

        # Separate punctuation so that sentence punctuation is retained.
        trailing_punctuation = ""
        while url and url[-1] in ".,!?;:)]}":
            trailing_punctuation = url[-1] + trailing_punctuation
            url = url[:-1]

        if is_allowed_url(url):
            return url + trailing_punctuation

        return "[UNAPPROVED_LINK_REMOVED]" + trailing_punctuation

    return re.sub(url_pattern, replace_url, text)


def apply_output_guard(response):
    """Apply all output-safety transformations in sequence."""

    if not isinstance(response, str):
        raise TypeError("Response must be a string.")

    guarded = mask_sensitive_information(response)
    guarded = remove_unapproved_links(guarded)

    return guarded
