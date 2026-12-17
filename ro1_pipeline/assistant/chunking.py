"""
assistant/chunking.py - split the knowledge base into chunks BY SECTION.

Every chunk keeps the section number and title as metadata, so an answer can cite "§3.6 Evaluation".
 * Markdown headings (#..######) define sections. Numbered headings ("3.4 Analytical Approach",
   "Table 3.4: ...", "CHAPTER 3: ...", "V.2 ...") give the section number; unnumbered sub-headings inherit the
   number of the nearest numbered parent ("§2.4.1 > Tree-based Ensemble Models").
 * A section longer than `max_words` is split on sentence / table-row boundaries with `overlap_words` of overlap;
   table chunks repeat the table header rows.
 * Prose that follows a table inside a "Table x.y" heading is attributed to the parent section, not the table.
"""
import hashlib
import re
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
CHAPTER = re.compile(r"^CHAPTER\s+(\d+)\s*[:.]?\s*(.*)$", re.I)
TABLE = re.compile(r"^(Table\s+\d+(?:\.\d+)*)\s*[:.]\s*(.*)$", re.I)
NUMBERED = re.compile(r"^((?:[A-Z]{1,3}\.)?\d+(?:\.\d+)*)\.?\s+(.*)$")
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[\(\$])")


def parse_heading(text):
    """-> (kind, number, title)   kind in {chapter, table, numbered, plain}"""
    t = re.sub(r"[*`]", "", text).strip()          # keep underscores (R_s, segment_id)
    if m := CHAPTER.match(t):
        return "chapter", f"Chapter {m.group(1)}", m.group(2).strip().title()
    if m := TABLE.match(t):
        return "table", m.group(1).title(), m.group(2).strip()
    if m := NUMBERED.match(t):
        return "numbered", m.group(1), m.group(2).strip()
    return "plain", "", t


def _label(kind, number, title, parent_number):
    if kind == "chapter":
        return f"{number}: {title}"
    if kind == "table":
        return f"{number}: {title}"
    if kind == "numbered":
        return f"§{number} {title}"
    if parent_number:
        return f"§{parent_number} > {title}"
    return title


def split_markdown_sections(text, exclude_title_regex=None, skip_title_block=False):
    """-> list of dict(label, number, title, body). Empty sections are dropped."""
    excl = re.compile(exclude_title_regex, re.I) if exclude_title_regex else None
    stack = []                                   # (level, kind, number, title)
    sections, cur = [], None

    def start(level, kind, number, title):
        nonlocal cur
        parent_number = next((n for (_, k, n, _) in reversed(stack) if n and k in ("numbered", "chapter")), "")
        cur = {"level": level, "kind": kind, "number": number or parent_number, "title": title,
               "label": _label(kind, number, title, parent_number), "lines": [],
               "parent": next(((k, n, t) for (_, k, n, t) in reversed(stack) if k in ("numbered", "chapter")), None),
               "excluded": bool(excl and excl.search(title))}
        sections.append(cur)

    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            level = len(m.group(1))
            kind, number, title = parse_heading(m.group(2))
            while stack and stack[-1][0] >= level:
                stack.pop()
            start(level, kind, number, title)
            stack.append((level, kind, number, title))
        elif cur is not None:
            cur["lines"].append(line)
    # inherit exclusion from an excluded ancestor
    out, excluded_levels = [], []
    for s in sections:
        while excluded_levels and excluded_levels[-1] >= s["level"]:
            excluded_levels.pop()
        if s["excluded"]:
            excluded_levels.append(s["level"])
        if excluded_levels or (skip_title_block and s["level"] == 1):
            continue                                  # (level-1 title block = cover page; its children are kept)
        body = "\n".join(s["lines"]).strip()
        if s["kind"] == "table" and body:            # table block -> table label; trailing prose -> parent
            lines = body.split("\n")
            i = 0
            while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith("|")):
                i += 1
            table_part, prose = "\n".join(lines[:i]).strip(), "\n".join(lines[i:]).strip()
            if table_part:
                out.append({**s, "body": table_part})
            if prose and s["parent"]:
                k, n, t = s["parent"]
                out.append({**s, "kind": k, "number": n, "title": t, "label": _label(k, n, t, ""), "body": prose})
            continue
        if body:
            out.append({**s, "body": body})
    return out


def split_text_sections(text, title="Evaluation summary"):
    """Plain-text report: sections start with lines like 'B0. SWIN ...' or 'C. ABLATION ...'."""
    head = re.compile(r"^([A-Z]\d?)\.\s+(.+)$")
    sections, cur = [], {"number": "", "title": title, "lines": []}
    for line in text.splitlines():
        m = head.match(line.strip()) if not line.startswith(" ") else None
        if m:
            sections.append(cur)
            cur = {"number": m.group(1), "title": m.group(2).strip().title(), "lines": []}
        else:
            cur["lines"].append(line)
    sections.append(cur)
    out = []
    for s in sections:
        body = "\n".join(s["lines"]).strip("= \n")
        if len(body.split()) >= 6:
            label = f"{title} {s['number']}: {s['title']}" if s["number"] else f"{title}: {s['title']}"
            out.append({"label": label, "number": s["number"], "title": s["title"], "body": body})
    return out


def _units(body, max_words):
    """Atomic pieces: table rows, lines (list items / paragraphs), or sentences of very long lines."""
    units = []
    for line in body.split("\n"):
        if not line.strip():
            continue
        if line.lstrip().startswith("|"):
            units.append(("row", line))
        elif len(line.split()) > max_words:
            units.extend(("text", sent) for sent in SENTENCE.split(line) if sent.strip())
        else:
            units.append(("text", line))
    return units


def pack(body, max_words, overlap_words):
    """Pack units into chunks of <= max_words with overlap; repeat table headers in table chunks."""
    units = _units(body, max_words)
    if not units:
        return []
    # remember header rows (first two consecutive table rows) for each table
    headers, cur_hdr, prev_row = {}, [], False
    tagged = []
    tid = 0
    for kind, text in units:
        if kind == "row":
            if not prev_row:
                tid += 1
                cur_hdr = []
            if len(cur_hdr) < 2:
                cur_hdr.append(text)
            headers[tid] = list(cur_hdr)
            tagged.append((kind, text, tid, len(cur_hdr) <= 2 and text in cur_hdr))
            prev_row = True
        else:
            tagged.append((kind, text, 0, False))
            prev_row = False
    chunks, cur, cw = [], [], 0
    for unit in tagged:
        w = len(unit[1].split())
        if cur and cw + w > max_words:
            chunks.append(cur)
            keep, kw = [], 0
            for x in reversed(cur):
                xw = len(x[1].split())
                if kw + xw > overlap_words:
                    break
                keep.insert(0, x)
                kw += xw
            cur, cw = keep, kw
        cur.append(unit)
        cw += w
    if cur:
        chunks.append(cur)
    result = []
    for ch in chunks:
        lines = [u[1] for u in ch]
        first = ch[0]
        if first[0] == "row" and not first[3]:        # continuation of a table -> repeat header
            lines = headers[first[2]] + lines
        result.append("\n".join(lines))
    return result


def chunk_source(path, kind, tag, max_words=170, overlap_words=30, exclude_title_regex=None, simulated=None,
                 skip_title_block=False):
    """-> list of chunk dicts for one source file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    sim = ("SIMULATED" in text[:400]) if simulated is None else bool(simulated)
    sections = (split_text_sections(text) if kind == "text_sections"
                else split_markdown_sections(text, exclude_title_regex, skip_title_block))
    chunks = []
    for s in sections:
        for i, body in enumerate(pack(s["body"], max_words, overlap_words)):
            if len(body.split()) < 6:
                continue
            cid = hashlib.md5(f"{tag}|{s['label']}|{i}|{body[:60]}".encode()).hexdigest()[:10]
            chunks.append({"chunk_id": f"{tag}-{cid}", "source": path.name, "tag": tag,
                           "section_number": s["number"], "section_title": s["title"], "label": s["label"],
                           "part": i + 1, "text": body, "simulated": sim,
                           "embed_text": f"{s['label']}\n{body}"})
    return chunks
