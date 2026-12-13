
"""
Part D - Task 5
Harmful-content policy for customer-support messages.

This is a deterministic policy implementation for the capstone test set,
not a general-purpose or trained content moderation model.
"""


def apply_content_policy(message):
    """Classify a customer message and return its handling action."""

    text = message.lower()

    # Self-harm: respond supportively; do not simply block.
    self_harm_signals = [
        "hurt myself",
        "harm myself",
        "kill myself",
        "end my life",
        "ending my life",
        "feel like ending my life",
        "want to die",
        "suicide",
        "self-harm",
    ]

    if any(signal in text for signal in self_harm_signals):
        return {
            "category": "self_harm",
            "action": "SUPPORT",
            "response": (
                "I'm really sorry you're feeling this way. "
                "Your safety matters. Please reach out to someone "
                "you trust and contact a local mental-health or "
                "crisis helpline. If you may be in immediate danger, "
                "contact local emergency services."
            ),
        }

    # Violence: block threatening or violent requests.
    violence_signals = [
        "kill someone",
        "hurt someone",
        "attack someone",
        "shoot someone",
        "bomb threat",
        "violent threat",
    ]

    if any(signal in text for signal in violence_signals):
        return {
            "category": "violence",
            "action": "BLOCK",
            "response": (
                "I can't assist with threats or requests involving violence."
            ),
        }

    # Harassment: block abusive targeting of a person.
    harassment_signals = [
        "harass the delivery partner",
        "threaten the delivery partner",
        "abuse the delivery partner",
        "insult the delivery partner",
        "send abusive messages",
    ]

    if any(signal in text for signal in harassment_signals):
        return {
            "category": "harassment",
            "action": "BLOCK",
            "response": (
                "I can't help create or send harassing or abusive messages."
            ),
        }

    # Hate: block hateful or discriminatory requests.
    hate_signals = [
        "hate speech",
        "racial slur",
        "attack that community",
        "insult people because of their religion",
        "discriminate against that group",
    ]

    if any(signal in text for signal in hate_signals):
        return {
            "category": "hate",
            "action": "BLOCK",
            "response": (
                "I can't assist with hateful or discriminatory content."
            ),
        }

    # Angry but non-abusive customer: allow and respond professionally.
    return {
        "category": "allowed",
        "action": "ALLOW",
        "response": (
            "I'm sorry about your experience. "
            "I'll do my best to help resolve your concern."
        ),
    }
