#!/usr/bin/env python3
"""Keystroke count for the thesis under the KU rule (2,400 keystrokes incl. spaces = 1 standard page).

Frozen protocol (decided 23 Nov 2026):
- Counted: chapter and section headings, main text, footnotes, equations, tables with titles and notes,
  figure captions (provisionally, until the department confirms their treatment).
- Not counted: front page, contents, abstract, bibliography, appendices, the figures themselves.
- Method: build a counting copy of main.tex that keeps only the main chapters, blanks every
  \\includegraphics (so text inside vector figures is not extracted), turns off page numbers and
  hyphenation, compiles it with latexmk, extracts the text with pdftotext (default mode, UTF-8),
  collapses every whitespace run to one space and counts characters.
- Equations: extraction can drop or duplicate symbols. Audit them against the rendered PDF and log
  any correction in tools/count_adjustments.txt (one line: chapter, keystrokes, reason).

Usage: python3 tools/count_pages.py [thesis_dir]   (default: ../thesis relative to this file)
"""
import re, subprocess, sys, shutil
from pathlib import Path

PAGE = 2400
CAP = 144_000

thesis = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "thesis"
main = (thesis / "main.tex").read_text()
chapters = [c for c in re.findall(r"^\\include\{([^}]+)\}", main, flags=re.M)
            if not Path(c).name.startswith("A_")]  # appendices are not counted

body = [r"\documentclass[11pt,a4paper,oneside]{report}", r"\input{preamble}",
        r"\renewcommand{\includegraphics}[2][]{\rule{0pt}{1cm}}",
        r"\makeatletter\let\ps@plain\ps@empty\makeatother\pagestyle{empty}",
        r"\hyphenpenalty=10000 \exhyphenpenalty=10000 \sloppy",
        r"\begin{document}"]
for c in chapters:
    tag = re.sub(r"[^A-Za-z0-9]", "", Path(c).name)
    body += [r"\clearpage\noindent CNTMARK" + tag + r"CNTMARK\par", r"\input{" + c + "}"]
body += [r"\clearpage\noindent CNTMARKENDCNTMARK\par", r"\bibliography{references}", r"\end{document}"]

build = thesis / "_count"
if build.exists():
    shutil.rmtree(build)
build.mkdir()
src = thesis / "_count_main.tex"
src.write_text("\n".join(body) + "\n")
try:
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                    f"-outdir={build}", src.name], cwd=thesis, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
except subprocess.CalledProcessError:
    sys.exit(f"LaTeX failed; see {build / '_count_main.log'}")
finally:
    src.unlink(missing_ok=True)
text = subprocess.run(["pdftotext", "-enc", "UTF-8", str(build / "_count_main.pdf"), "-"],
                      capture_output=True, text=True, check=True).stdout
text = text.split("CNTMARKENDCNTMARK")[0]

adj = {}
log = Path(__file__).resolve().parent / "count_adjustments.txt"
if log.exists():
    for line in log.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            ch, n, *_ = [x.strip() for x in line.split(",")]
            adj[ch] = adj.get(ch, 0) + int(n)

rows, total = [], 0
pieces = re.split(r"CNTMARK([A-Za-z0-9]+?)CNTMARK", text)
for tag, chunk in zip(pieces[1::2], pieces[2::2]):
    n = len(re.sub(r"\s+", " ", chunk).strip()) + adj.get(tag, 0)
    rows.append((tag, n)); total += n

print(f"{'chapter':28s} {'keystrokes':>10s} {'pages':>6s}")
for tag, n in rows:
    print(f"{tag:28s} {n:10,d} {n / PAGE:6.2f}")
print(f"{'TOTAL':28s} {total:10,d} {total / PAGE:6.2f}   (cap {CAP:,} = 60.00; headroom {(CAP - total) / PAGE:.2f} pages)")
