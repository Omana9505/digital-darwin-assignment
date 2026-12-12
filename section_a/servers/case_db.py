"""MCP server case_db: applicants, cases and an applicant's case history. Run: python servers/case_db.py"""
from _common import csv_list, db, maybe_fail
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("case_db")


def _case(r):
    return {"case_id": r["case_id"], "applicant_id": r["applicant_id"], "product_code": r["product_code"],
            "emi_inr": r["emi_inr"], "status": r["status"], "decided_at": r["decided_at"],
            "reason_codes": csv_list(r["reason_codes"])}


@mcp.tool()
def applicant_get(applicant_id: str) -> dict:
    """Return an applicant's name and date of birth from the database."""
    maybe_fail("applicant_get")
    with db() as con:
        r = con.execute("SELECT applicant_id, name, dob FROM applicants WHERE applicant_id=?",
                        (applicant_id,)).fetchone()
    if r is None:
        return {"found": False, "applicant_id": applicant_id}
    return {"found": True, "applicant_id": r["applicant_id"], "name": r["name"], "dob": r["dob"]}


@mcp.tool()
def case_get(case_id: str) -> dict:
    """Return one loan case (applicant, product, EMI, status, decision date, reason codes)."""
    maybe_fail("case_get")
    with db() as con:
        r = con.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
    if r is None:
        return {"found": False, "case_id": case_id}
    return {"found": True, **_case(r)}


@mcp.tool()
def case_history(applicant_id: str) -> dict:
    """Return all cases of an applicant (newest decision first), including past rejections."""
    maybe_fail("case_history")
    with db() as con:
        rows = con.execute("SELECT * FROM cases WHERE applicant_id=? ORDER BY decided_at DESC, case_id",
                           (applicant_id,)).fetchall()
    return {"applicant_id": applicant_id, "cases": [_case(r) for r in rows]}


if __name__ == "__main__":
    mcp.run()
