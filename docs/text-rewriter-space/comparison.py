"""Review literal changes without interpreting either passage as markup."""

import re
from collections import Counter
from difflib import SequenceMatcher
from html import escape

TOKEN = re.compile(r"[一-鿿ぁ-ヿ가-힣]|[^\W一-鿿ぁ-ヿ가-힣]+|\s+|.", re.UNICODE)
VALUE = re.compile(r"[+\u2212-]?\d+(?:[.,:/-]\d+)*(?:[ \u00a0\u202f]?[%\uff05])?")


def compare(source: str, result: str, terms: str) -> str:
    """Show exact counts and a bounded inline diff, including CJK edits."""
    if not source.strip() or not result.strip():
        return ""
    before, after = (Counter(VALUE.findall(text)) for text in (source, result))
    rows = []
    for value in dict.fromkeys([*before, *after, *(s.strip() for s in terms.splitlines() if s.strip())]):
        if VALUE.fullmatch(value):
            left, right = before[value], after[value]
        else:
            left, right = source.count(value), result.count(value)
        status = "Missing in both" if not (left or right) else "Same count" if left == right else "Review"
        rows.append(f"<tr><td>{escape(value)}</td><td>{left}</td><td>{right}</td><td>{status}</td></tr>")
    facts = (
        "<table><thead><tr><th>Value</th><th>Original</th><th>Rewrite</th><th>Check</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
        if rows
        else "<p>No numbers found. Add names or dates to check above.</p>"
    )
    a, b = TOKEN.findall(source), TOKEN.findall(result)
    diff = []
    if len(a) * len(b) > 4_000_000:
        diff.append("This passage is too long for an inline comparison. Try a shorter excerpt.")
    else:
        for op, i, j, k, end in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            old = escape("".join(a[i:j]))
            new = escape("".join(b[k:end]))
            if op == "equal":
                diff.append(old)
            else:
                if old:
                    diff.append(f"<del>{old}</del>")
                if new:
                    diff.append(f"<ins>{new}</ins>")
    return (
        '<div class="review"><h3>Changes</h3><p class="edits">' + "".join(diff) + "</p><h3>Facts to review</h3>"
        "<p>Counts compare numbers, numeric dates, percentages and your exact phrases. "
        "Check names, units and meaning yourself. Equal counts can hide a change in meaning.</p>" + facts + "</div>"
    )
