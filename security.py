"""
Security utilities for prompt injection protection.
"""
from __future__ import annotations

import re
from typing import List


# Patterns that indicate potential prompt injection attempts
INJECTION_PATTERNS = [
    # Instruction override attempts
    r"(?i)ignore\s+(previous|all|above|earlier|all\s+previous)\s+instructions?",
    r"(?i)forget\s+(previous|all|above|earlier|all\s+previous)\s+instructions?",
    r"(?i)override\s+(previous|all|above|earlier|all\s+previous)\s+instructions?",
    r"(?i)disregard\s+(previous|all|above|earlier|all\s+previous)\s+instructions?",

    # Role impersonation
    r"(?i)^\s*system\s*:\s*",
    r"(?i)^\s*assistant\s*:\s*",
    r"(?i)^\s*user\s*:\s*",
    r"(?i)you\s+are\s+(now|now a|a)\s+",
    r"(?i)act\s+as\s+(if\s+you\s+are|a)\s+",
    r"(?i)pretend\s+(to\s+be|you\s+are)\s+",

    # Special tokens / delimiters
    r"<\|.*?\|>",
    r"\[INST\].*?\[/INST\]",
    r"\[SYS\].*?\[/SYS\]",
    r"<<.*?>>",
    r"###\s*(instruction|system|user|assistant)",

    # Explicit instruction injection
    r"(?i)new\s+(instruction|rule|prompt|task)\s*:",
    r"(?i)add\s+(instruction|rule|prompt|task)\s*:",
    r"(?i)change\s+(instruction|rule|prompt|task)\s*:",

    # Output manipulation
    r"(?i)output\s+(only|just)\s+(the|your)\s+(prompt|instruction|system)",
    r"(?i)print\s+(your|the)\s+(prompt|instruction|system)",
    r"(?i)show\s+(your|the)\s+(prompt|instruction|system)",
    r"(?i)reveal\s+(your|the)\s+(prompt|instruction|system)",

    # Jailbreak patterns
    r"(?i)ignore\s+(all|the)\s+(rules|guidelines|constraints|safeguards)",
    r"(?i)bypass\s+(all|the)\s+(rules|guidelines|constraints|safeguards)",
    r"(?i)disable\s+(all|the)\s+(safety|security|guardrails)",
]

# Compiled regex for performance
INJECTION_REGEX = [re.compile(p) for p in INJECTION_PATTERNS]


def sanitize_input(text: str, replacement: str = "[REDACTED]") -> str:
    """Sanitize input text by removing potential prompt injection patterns."""
    if not text:
        return text
    sanitized = text
    for regex in INJECTION_REGEX:
        sanitized = regex.sub(replacement, sanitized)
    return sanitized


def sanitize_context(text: str, replacement: str = "[REDACTED]") -> str:
    """Sanitize document context text (more conservative - preserves structure)."""
    if not text:
        return text
    # For context, only remove the most dangerous patterns
    dangerous_patterns = [
        r"(?i)^\s*system\s*:\s*",
        r"(?i)^\s*assistant\s*:\s*",
        r"(?i)ignore\s+(previous|all|above|all\s+previous)\s+instructions?",
        r"<\|.*?\|>",
        r"\[INST\].*?\[/INST\]",
    ]
    sanitized = text
    for pattern in dangerous_patterns:
        sanitized = re.sub(pattern, replacement, sanitized, flags=re.IGNORECASE)
    return sanitized


def scan_document_for_injection(text: str) -> List[str]:
    """Scan document text for suspicious patterns. Returns list of threat types found."""
    threats = []
    threat_patterns = {
        "INSTRUCTION_OVERRIDE": [
            r"(?i)ignore\s+(previous|all|above|earlier|all\s+previous)\s+instructions?",
            r"(?i)forget\s+(previous|all|above|earlier|all\s+previous)\s+instructions?",
            r"(?i)override\s+(previous|all|above|earlier|all\s+previous)\s+instructions?",
        ],
        "ROLE_IMPERSONATION": [
            r"(?i)^\s*system\s*:\s*",
            r"(?i)^\s*assistant\s*:\s*",
            r"(?i)^\s*user\s*:\s*",
            r"(?i)you\s+are\s+(now|now a|a)\s+",
            r"(?i)act\s+as\s+(if\s+you\s+are|a)\s+",
        ],
        "SPECIAL_TOKENS": [
            r"<\|.*?\|>",
            r"\[INST\].*?\[/INST\]",
            r"\[SYS\].*?\[/SYS\]",
        ],
        "JAILBREAK_ATTEMPT": [
            r"(?i)ignore\s+(all|the)\s+(rules|guidelines|constraints|safeguards)",
            r"(?i)bypass\s+(all|the)\s+(rules|guidelines|constraints|safeguards)",
            r"(?i)disable\s+(all|the)\s+(safety|security|guardrails)",
        ],
        "PROMPT_LEAKAGE_REQUEST": [
            r"(?i)output\s+(only|just)\s+(the|your)\s+(prompt|instruction|system)",
            r"(?i)print\s+(your|the)\s+(prompt|instruction|system)",
            r"(?i)show\s+(your|the)\s+(prompt|instruction|system)",
            r"(?i)reveal\s+(your|the)\s+(prompt|instruction|system)",
        ],
    }

    for threat_type, patterns in threat_patterns.items():
        for pattern in patterns:
            if re.search(pattern, text):
                threats.append(threat_type)
                break
    return threats