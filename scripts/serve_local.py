"""Serve the calculator on this computer only, filled from data/private/property.json.

The page on disk is never modified, so the shared version keeps its made-up example.
Results are computed by coldhollow.proforma, same as the public server.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from serve_calculator import serve

ANCHOR = "  render();\n\n  // Markdown export"


def page() -> str:
    prop = json.loads((ROOT / "data/private/property.json").read_text(encoding="utf-8"))
    html = (ROOT / "web/calculator/index.html").read_text(encoding="utf-8")
    if html.count(ANCHOR) != 1:
        raise RuntimeError("calculator page changed: update ANCHOR")
    note = "LOCAL ONLY: real data. Still placeholders: " + ", ".join(prop["placeholders"])
    inject = f"""  const P = {json.dumps(prop)};
  for (const [id, v] of Object.entries(P.inputs)) {{
    const el = document.getElementById(id);
    if (el) el.value = v;
  }}
  sel.value = P.town;
  const n = document.createElement('p');
  n.textContent = {json.dumps(note)};
  n.style.cssText = 'margin:0;padding:10px;background:#8B2F26;color:#fff;text-align:center';
  document.body.prepend(n);
"""
    return html.replace(ANCHOR, inject + ANCHOR)


if __name__ == "__main__":
    print("Real-data calculator: http://127.0.0.1:8770 (Ctrl+C to stop)")
    serve(port=8770, page_html=page())
