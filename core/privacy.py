"""
Privacy Sanitization Module
Detects and masks PII in sample data before it is sent to external LLMs.
"""
import re
from typing import List, Any

class PrivacySanitizer:
    # Basic regex patterns for PII
    PATTERNS = {
        "EMAIL": r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
        "PHONE": r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}",
        "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
        "CREDIT_CARD": r"\b(?:\d[ -]*?){13,16}\b"
    }

    @classmethod
    def sanitize(cls, text: str) -> str:
        if not isinstance(text, str):
            return text
        sanitized = text
        for label, pattern in cls.PATTERNS.items():
            sanitized = re.sub(pattern, f"[{label}_REDACTED]", sanitized)
        return sanitized

    @classmethod
    def sanitize_list(cls, data: List[Any]) -> List[Any]:
        return [cls.sanitize(str(item)) if isinstance(item, str) else item for item in data]
