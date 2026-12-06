def classify_intent_and_risk(text: str) -> tuple[str, str]:
    """Classify user query into banking intent and risk level (low/medium/high)."""
    lowered = text.lower()

    if any(word in lowered for word in ("transfer", "send money", "pay ")):
        return "transfer", "high"
    if any(word in lowered for word in ("block", "freeze", "lost card", "stolen")):
        return "card_block", "high"
    if any(word in lowered for word in ("balance", "account")):
        return "balance", "medium"
    if any(word in lowered for word in ("emi", "loan", "installment")):
        return "emi", "low"
    if any(word in lowered for word in ("policy", "limit", "interest", "rate", "document")):
        return "policy", "low"
    return "general", "low"
