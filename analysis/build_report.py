"""Assemble the Milestone 1 report draft from the section files (W5-TV4-03).

    python -m analysis.build_report [--root .] [--out report/milestone1_draft.md]

Each part (report/sections/*.md, report/tables/resources.md) becomes one chapter: its single '# ' heading turns into
'## <n>. <title>' (appendices: '## Phụ lục <X>. <title>') and every deeper heading moves down one level. A deeper heading
that starts with a section number gets the chapter prefix ('## 2. Setup' in chapter 5 -> '### 5.2. Setup'). Headings
inside fenced code blocks are left alone.

Relative links are rewritten for the output location: a link to another part (with or without '#anchor') becomes an
in-document anchor computed with GitHub's slug rules, including the '-1', '-2' suffixes of repeated headings; any other
relative link is re-based on the output directory. A part whose file does not exist yet becomes a chapter holding a TODO
note, and links to it point to that chapter. Anchors that do not exist in the target part are reported as warnings and
fall back to the chapter heading.

The section files stay the single source of truth: edit them, then rerun this script.

Python 3.7+, standard library only.
"""
import argparse
import logging
import os
import posixpath
import re
import sys
from collections import Counter
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

log = logging.getLogger("build_report")

DEFAULT_OUT = "report/milestone1_draft.md"
TITLE = "Báo cáo Mốc 1 — Document-level Event Causality Identification (bản nháp)"

Part = NamedTuple("Part", [("path", str), ("fallback_title", str), ("missing_note", str)])

CHAPTERS = (
    Part("report/sections/introduction.md", "Giới thiệu", ""),
    Part("report/sections/data_protocol.md", "Dữ liệu và giao thức đánh giá", ""),
    Part("report/sections/diffusECI.md", "DiffusECI và baseline RoBERTa-base", ""),
    Part("report/sections/ilif.md", "iLIF", ""),
    Part("report/sections/dreci.md", "Dr.ECI và các baseline LLM", ""),
    Part("report/sections/experiments.md", "Thực nghiệm", ""),
    Part("report/sections/error_analysis.md", "Phân tích lỗi tổng hợp và so sánh chéo",
         "Mục này nằm ở W5-TV4-02 (PR #58), chưa merge vào main. Chạy lại `python -m analysis.build_report` sau khi "
         "PR merge."),
)
APPENDICES = (
    Part("report/sections/reproduce_diffusECI.md", "Reproduce DiffusECI", ""),
    Part("report/sections/reproduce_ilif.md", "Reproduce iLIF", ""),
    Part("report/sections/reproduce_dreci.md", "Reproduce Dr.ECI", ""),
    Part("report/tables/resources.md", "Bảng tài nguyên", ""),
)
APPENDIX_LETTERS = "ABCDEFGHIJ"

HEADING = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
LINK = re.compile(r"(!?\[[^\]\n]*\])\(([^()\s]+)(\s+\"[^\"]*\")?\)")
EXTERNAL = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?[ \t]+(.*)$")  # "2. Title", "3.1. Title", "3.0 Title"


def slugify(text):
    # type: (str) -> str
    """GitHub heading anchor without the duplicate suffix."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # keep link text only
    text = re.sub(r"[^\w\- ]", "", text.strip().lower(), flags=re.UNICODE)
    return text.replace(" ", "-")


class Slugger(object):
    """Hand out unique anchors the way GitHub does: second 'x' becomes 'x-1', third 'x-2'."""

    def __init__(self):
        # type: () -> None
        self.seen = Counter()  # type: Counter

    def __call__(self, text):
        # type: (str) -> str
        base = slugify(text)
        slug = base
        while slug in self.seen:
            slug = "%s-%d" % (base, self.seen[base])
            self.seen[base] += 1
        self.seen[slug] += 1
        return slug


def split_fences(lines):
    # type: (Sequence[str]) -> List[Tuple[str, bool]]
    """Pair every line with True when it lies inside (or opens/closes) a fenced code block."""
    out = []  # type: List[Tuple[str, bool]]
    fence = None  # type: Optional[str]
    for line in lines:
        m = FENCE.match(line)
        if fence is None and m:
            fence = m.group(1)[0] * 3
            out.append((line, True))
        elif fence is not None:
            out.append((line, True))
            if m and m.group(1).startswith(fence):
                fence = None
        else:
            out.append((line, False))
    return out


class Chapter(object):
    """One part of the report: source lines, rewritten headings and the anchor map."""

    def __init__(self, part, label, number, root):
        # type: (Part, str, str, str) -> None
        self.part = part
        self.label = label  # "3." or "Phụ lục A."
        self.number = number  # "3" or "A": prefix for numbered sub-headings
        full = os.path.join(root, *part.path.split("/"))
        self.exists = os.path.isfile(full)
        self.lines = []  # type: List[Tuple[str, bool]]
        if self.exists:
            with open(full, encoding="utf-8-sig") as file:
                self.lines = split_fences(file.read().splitlines())
        self.title = part.fallback_title
        for line, fenced in self.lines:
            m = HEADING.match(line)
            if not fenced and m and len(m.group(1)) == 1:
                self.title = m.group(2)
                break
        self.heading = "%s %s" % (label, self.title)
        self.anchor = ""
        self.anchors = {}  # type: Dict[str, str]  # anchor inside the part file -> anchor in the report
        self.headings = {}  # type: Dict[int, str]  # line index -> rewritten heading line

    def assign_anchors(self, global_slugs):
        # type: (Slugger) -> None
        self.anchor = global_slugs(self.heading)
        local = Slugger()
        seen_h1 = False
        for i, (line, fenced) in enumerate(self.lines):
            m = HEADING.match(line)
            if fenced or not m:
                continue
            level, text = len(m.group(1)), m.group(2)
            original = local(text)
            if level == 1 and not seen_h1:
                seen_h1 = True
                self.anchors[original] = self.anchor
                self.headings[i] = "## " + self.heading
                continue
            numbered = NUMBERED.match(text)
            if numbered:
                text = "%s.%s. %s" % (self.number, numbered.group(1), numbered.group(2))
            self.anchors[original] = global_slugs(text)
            self.headings[i] = "#" * min(level + 1, 6) + " " + text


def rewrite_link(target, source_dir, chapters, out_dir, warnings):
    # type: (str, str, Dict[str, Chapter], str, List[str]) -> str
    """Return the link target as seen from the report file."""
    if EXTERNAL.match(target):
        return target
    path, _, anchor = target.partition("#")
    resolved = posixpath.normpath(posixpath.join(source_dir, path)) if path else None
    if resolved is None:
        return target  # same-file anchor; handled by the caller
    trailing = "/" if path.endswith("/") else ""
    chapter = chapters.get(resolved)
    if chapter is None:
        rel = posixpath.relpath(resolved, out_dir) + trailing
        return rel + ("#" + anchor if anchor else "")
    if not anchor:
        return "#" + chapter.anchor
    if anchor in chapter.anchors:
        return "#" + chapter.anchors[anchor]
    warnings.append("anchor #%s not found in %s" % (anchor, resolved))
    return "#" + chapter.anchor


def render_chapter(chapter, chapters, out_dir, warnings):
    # type: (Chapter, Dict[str, Chapter], str, List[str]) -> List[str]
    if not chapter.exists:
        return ["## " + chapter.heading, "", "> **TODO:** chưa có `%s`. %s" % (chapter.part.path,
                                                                                  chapter.part.missing_note), ""]
    source_dir = posixpath.dirname(chapter.part.path)
    out = []  # type: List[str]

    def fix(match):
        # type: (re.Match) -> str
        text, target, title = match.group(1), match.group(2), match.group(3) or ""
        if target.startswith("#"):
            anchor = target[1:]
            if anchor in chapter.anchors:
                new = "#" + chapter.anchors[anchor]
            else:
                warnings.append("anchor #%s not found in %s" % (anchor, chapter.part.path))
                new = target
        else:
            new = rewrite_link(target, source_dir, chapters, out_dir, warnings)
        return "%s(%s%s)" % (text, new, title)

    for i, (line, fenced) in enumerate(chapter.lines):
        if i in chapter.headings:
            out.append(chapter.headings[i])
        elif fenced:
            out.append(line)
        else:
            out.append(LINK.sub(fix, line))
    while out and not out[-1].strip():
        out.pop()
    return out + [""]


def build(root=".", out_path=DEFAULT_OUT):
    # type: (str, str) -> Tuple[str, List[str]]
    """Return (markdown, warnings)."""
    parts = [Chapter(p, "%d." % (k + 1), str(k + 1), root) for k, p in enumerate(CHAPTERS)]
    parts += [Chapter(p, "Phụ lục %s." % APPENDIX_LETTERS[k], APPENDIX_LETTERS[k], root)
              for k, p in enumerate(APPENDICES)]
    slugs = Slugger()
    slugs(TITLE)
    slugs("Mục lục")
    for chapter in parts:
        chapter.assign_anchors(slugs)
    by_path = {c.part.path: c for c in parts}
    out_dir = posixpath.dirname(out_path)
    warnings = []  # type: List[str]

    missing = [c for c in parts if not c.exists]
    lines = ["# " + TITLE, "",
             "> Tệp được tạo bằng `python -m analysis.build_report`. Không chỉnh sửa thủ công: sửa trong các file nguồn "
             "(`report/sections/*.md`, `report/tables/resources.md`) rồi chạy lại lệnh.", ""]
    if missing:
        lines += ["> **Còn thiếu:** " + "; ".join("%s (`%s`)" % (c.heading, c.part.path) for c in missing) + ".", ""]
    lines += ["## Mục lục", ""]
    lines += ["- [%s](#%s)%s" % (c.heading, c.anchor, "" if c.exists else " — TODO") for c in parts]
    lines.append("")
    for chapter in parts:
        lines += render_chapter(chapter, by_path, out_dir, warnings)
    return "\n".join(lines).rstrip("\n") + "\n", warnings


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    p = argparse.ArgumentParser(description="Assemble the Milestone 1 report draft from report/sections/*.md")
    p.add_argument("--root", default=".", help="repository root (default: current directory)")
    p.add_argument("--out", default=DEFAULT_OUT, help="output path relative to --root (default %(default)s)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out_rel = args.out.replace(os.sep, "/")
    text, warnings = build(args.root, out_rel)
    for message in warnings:
        log.warning("%s", message)
    out = os.path.join(args.root, *out_rel.split("/"))
    parent = os.path.dirname(out)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    with open(out, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    log.info("wrote %s (%d warnings)", out_rel, len(warnings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
