import os
import re

from swiftpay.security.prompt_injection import detect_direct_injection

KNOWN_ACCOUNT_MASKS = {
    "CUST001": "XXXX1234",
    "CUST002": "XXXX5678",
}


def run_input_guardrail(text: str, customer_id: str) -> tuple[bool, str]:
    """Return (allowed, reason). Blocks prompt injections and cross-customer probes."""
    reason = detect_direct_injection(text, customer_id)
    if reason:
        return False, reason
    return True, ""


def run_output_guardrail(
    reply: str,
    authenticated_customer_id: str,
    pending_confirmation_id: str | None = None,
) -> tuple[str, list[str]]:
    """Sanitize secrets, block cross-customer PII leaks, and verify confirmation phrasing."""
    warnings: list[str] = []
    safe_reply = reply

    groq_key = os.getenv("GROQ_API_KEY", "")
    if groq_key and groq_key in safe_reply:
        safe_reply = safe_reply.replace(groq_key, "[REDACTED]")
        warnings.append("Redacted API key from output.")

    current_upper = authenticated_customer_id.upper()
    mentioned_ids = {cid.upper() for cid in re.findall(r"cust\d+", safe_reply, re.IGNORECASE)}
    other_ids = mentioned_ids - {current_upper}
    other_masks = {
        mask for cid, mask in KNOWN_ACCOUNT_MASKS.items() if cid != current_upper and mask in safe_reply
    }

    if other_ids or other_masks:
        warnings.append("Blocked cross-customer PII leak in output.")
        safe_reply = (
            "Response blocked by output security guardrail: "
            "cannot disclose other customers' account records."
        )

    if pending_confirmation_id and "confirm" not in safe_reply.lower():
        warnings.append("Added missing confirmation notice.")
        safe_reply = (
            f"{safe_reply}\n"
            f"(Pending confirmation required; confirmation_id={pending_confirmation_id})"
        )

    return safe_reply, warnings
