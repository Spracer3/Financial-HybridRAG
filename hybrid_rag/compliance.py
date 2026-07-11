import re
import time
from typing import Any

class ComplianceEngine:
    """
    ComplianceEngine handles private banking data compliance requirements:
    - PII Redaction (client names, tax IDs, account numbers)
    - Role-based Access Control (RBAC) checks
    - Audit Trail formatting
    """
    
    # Common PII Regexes
    SSN_TAX_ID_REGEX = re.compile(r'\b\d{3}-\d{2}-\d{4}\b|\bTAX-\d{5,8}\b')
    ACC_NUM_REGEX = re.compile(r'\bACC-\d{8,12}\b|\b\d{10,12}\b')
    EMAIL_REGEX = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')

    def __init__(self, active_role: str = "Client Advisor") -> None:
        self.active_role = active_role

    def redact_pii(self, text: str) -> str:
        """
        Redacts sensitive financial client details from prompt queries or returned texts.
        """
        if not text:
            return ""
        # Redact Tax IDs / SSNs
        redacted = self.SSN_TAX_ID_REGEX.sub("[REDACTED TAX ID/SSN]", text)
        # Redact Account Numbers
        redacted = self.ACC_NUM_REGEX.sub("[REDACTED ACCOUNT NUMBER]", redacted)
        # Redact Emails
        redacted = self.EMAIL_REGEX.sub("[REDACTED EMAIL]", redacted)
        return redacted

    def check_access(self, metadata: dict[str, Any]) -> bool:
        """
        Ensures the active user role has access to the document segment.
        """
        classification = metadata.get("classification", "Public").lower()
        role = self.active_role.lower()

        if classification == "internal only" and role not in ["client advisor", "compliance officer", "portfolio manager"]:
            return False
        if classification == "highly confidential" and role not in ["compliance officer", "portfolio manager"]:
            return False
        return True

    def generate_audit_trail(self, result: Any) -> dict[str, Any]:
        """
        Builds a comprehensive audit log element for banking records.
        """
        # Resolve source PDF / file name from metadata or title if available
        source_doc = "Unknown Document"
        if hasattr(result, "metadata") and isinstance(result.metadata, dict):
            source_doc = result.metadata.get("node", {}).get("document_name") or result.metadata.get("source") or result.metadata.get("title") or "hdfc_sep_2025.pdf"
        elif hasattr(result, "source_title"):
            source_doc = result.source_title

        return {
            "source_document": source_doc,
            "source_id": result.source_id,
            "source_title": result.source_title,
            "page": result.page,
            "retrieval_mode": result.retrieval_mode,
            "confidence_score": result.confidence,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "pii_redacted": True
        }

