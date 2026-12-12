"""MCP server kyc_rules: ID format check, name match score, required documents. Run: python servers/kyc_rules.py"""
import re

from _common import csv_list, db, maybe_fail
from app.textutils import name_score, norm_digits
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("kyc_rules")


@mcp.tool()
def validate_id_format(id_type: str, value: str) -> dict:
    """Check the format of an ID number. id_type: 'aadhaar' or 'pan'. Never echoes the number back."""
    maybe_fail("validate_id_format")
    v = norm_digits(value or "").strip()
    t = (id_type or "").lower()
    if t == "aadhaar":
        masked = bool(re.fullmatch(r"(?:[Xx*]{4}[ \-]?){2}\d{4}", v))
        digits = re.sub(r"[ \-]", "", v)
        full = bool(re.fullmatch(r"\d{12}", digits))
        return {"id_type": t, "valid": masked or full, "masked": masked, "full_unmasked": full}
    if t == "pan":
        ok = bool(re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", v.upper()))
        return {"id_type": t, "valid": ok, "masked": False, "full_unmasked": False}
    return {"id_type": t, "valid": False, "masked": False, "full_unmasked": False, "reason": "unsupported id_type"}


@mcp.tool()
def name_match_score(name_a: str, name_b: str) -> dict:
    """Similarity of two person names from 0 to 1 (order-insensitive, tolerant to typos and a missing middle name)."""
    maybe_fail("name_match_score")
    return {"name_a": name_a, "name_b": name_b, "score": name_score(name_a, name_b)}


@mcp.tool()
def required_docs(product_code: str, present_doc_types: list[str] | None = None) -> dict:
    """Documents required for a loan product, and which of them are missing given the types already present."""
    maybe_fail("required_docs")
    with db() as con:
        r = con.execute("SELECT required_docs FROM products WHERE product_code=?", (product_code,)).fetchone()
    if r is None:
        return {"found": False, "product_code": product_code}
    req = csv_list(r["required_docs"])
    present = set(present_doc_types or [])
    return {"found": True, "product_code": product_code, "required": req,
            "missing": [d for d in req if d not in present]}


if __name__ == "__main__":
    mcp.run()
