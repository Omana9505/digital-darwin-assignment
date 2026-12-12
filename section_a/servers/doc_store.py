"""MCP server doc_store: case documents, document text, product definitions. Run: python servers/doc_store.py"""
from _common import csv_list, db, docs_dir, maybe_fail
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("doc_store")


@mcp.tool()
def case_docs(case_id: str) -> dict:
    """List the ids of the documents uploaded for a loan case."""
    maybe_fail("case_docs")
    with db() as con:
        rows = con.execute("SELECT doc_id FROM documents WHERE case_id=? ORDER BY doc_id", (case_id,)).fetchall()
    return {"case_id": case_id, "doc_ids": [r["doc_id"] for r in rows]}


@mcp.tool()
def doc_get_text(doc_id: str) -> dict:
    """Return the full text of one document (file <doc_id>.txt). Fails if the file does not exist."""
    maybe_fail("doc_get_text")
    safe = "".join(c for c in doc_id if c.isalnum() or c in "-_")
    path = docs_dir() / f"{safe}.txt"
    if safe != doc_id or not path.is_file():
        raise FileNotFoundError(f"document text not available for {doc_id}")
    return {"doc_id": doc_id, "text": path.read_text(encoding="utf-8")}


@mcp.tool()
def product_get(product_code: str) -> dict:
    """Return a loan product (PL personal, BL business, GL gold) and its required documents."""
    maybe_fail("product_get")
    with db() as con:
        r = con.execute("SELECT product_code, required_docs FROM products WHERE product_code=?",
                        (product_code,)).fetchone()
    if r is None:
        return {"found": False, "product_code": product_code}
    return {"found": True, "product_code": r["product_code"], "required_docs": csv_list(r["required_docs"])}


if __name__ == "__main__":
    mcp.run()
