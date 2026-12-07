#!/usr/bin/env bash
# Build the report: report/report.md -> docs/index.html (self-contained web page for GitHub Pages)
# and docs/report.pdf. Pipeline: pandoc (markdown -> standalone HTML, citations) -> KaTeX (formulas
# rendered ahead of time, stylesheet and fonts inlined) -> WeasyPrint (HTML -> A4 PDF). No LaTeX needed.
# Tools: PANDOC and WEASYPRINT env vars, else from PATH; node with KaTeX. One-off setup:
#   python3 -m venv ~/.venvs/report && ~/.venvs/report/bin/pip install pypandoc_binary weasyprint
#   mkdir -p ~/.cache/katex-build && (cd ~/.cache/katex-build && npm install katex)
#   PANDOC=$(~/.venvs/report/bin/python -c 'import pypandoc;print(pypandoc.get_pandoc_path())') \
#   WEASYPRINT=~/.venvs/report/bin/weasyprint report/build.sh
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
PANDOC="${PANDOC:-pandoc}"
WEASYPRINT="${WEASYPRINT:-weasyprint}"
command -v "$PANDOC" >/dev/null || { echo "pandoc not found (set PANDOC)" >&2; exit 1; }
command -v "$WEASYPRINT" >/dev/null || { echo "weasyprint not found (set WEASYPRINT)" >&2; exit 1; }
command -v node >/dev/null || { echo "node not found" >&2; exit 1; }

mkdir -p "$root/docs"
html="$root/docs/index.html"
cd "$here"  # bibliography/csl paths in the front matter are relative to this folder
"$PANDOC" "$here/report.md" --lua-filter "$here/math_raw.lua" \
    --from markdown --to html5 --standalone \
    --toc --toc-depth=1 --section-divs \
    --citeproc \
    --css "$here/style.css" --resource-path "$here" --embed-resources \
    --metadata toc-title="Contents" \
    --output "$html"
node "$here/katex_render.js" "$html"
"$WEASYPRINT" --quiet "$html" "$root/docs/report.pdf"
ls -la "$html" "$root/docs/report.pdf" | awk '{print $5, $NF}'
command -v pdfinfo >/dev/null && pdfinfo "$root/docs/report.pdf" | grep -E '^Pages'
