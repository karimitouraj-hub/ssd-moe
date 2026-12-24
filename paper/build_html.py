"""Build standalone, self-contained HTML academic reader files (with inlined vector SVGs,
properly protected KaTeX math blocks, and print-to-PDF CSS) for paper_draft.md and
arxiv_2608_18261_comparison.md so they open cleanly in any browser (Brave/Chrome/Edge).
"""

from __future__ import annotations

import re
from pathlib import Path
from markdown_it import MarkdownIt


PAPER_DIR = Path(r"C:\Users\karim\ssd_moe\paper")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"
    onload="renderMathInElement(document.body, {{
      delimiters: [
        {{left: '$$', right: '$$', display: true}},
        {{left: '$', right: '$', display: false}}
      ],
      throwOnError: false
    }});"></script>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      --accent: #1d4ed8;
      --code-bg: #f1f5f9;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 36px 20px 72px;
      background: var(--bg);
      color: var(--ink);
      font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
      line-height: 1.68;
      font-size: 15.5px;
    }}
    .nav-bar {{
      max-width: 1060px;
      margin: 0 auto 18px;
      display: flex;
      gap: 12px;
      align-items: center;
      font-size: 13.5px;
    }}
    .nav-bar a {{
      text-decoration: none;
      padding: 7px 14px;
      border-radius: 6px;
      background: #e2e8f0;
      color: #0f172a;
      font-weight: 600;
    }}
    .nav-bar a.active {{
      background: var(--accent);
      color: #ffffff;
    }}
    main {{
      max-width: 1060px;
      margin: 0 auto;
      background: var(--card);
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 48px 56px;
      box-shadow: 0 4px 20px rgba(15, 23, 42, 0.05);
    }}
    h1 {{
      font-size: 27px;
      line-height: 1.28;
      margin-top: 0;
      margin-bottom: 12px;
      color: #0f172a;
      letter-spacing: -0.015em;
    }}
    h2 {{
      font-size: 20px;
      margin-top: 36px;
      margin-bottom: 12px;
      padding-bottom: 6px;
      border-bottom: 2px solid #e2e8f0;
      color: #0f172a;
    }}
    h3 {{
      font-size: 16.5px;
      margin-top: 26px;
      margin-bottom: 8px;
      color: #1e293b;
    }}
    hr {{
      border: none;
      border-top: 1px solid #e2e8f0;
      margin: 26px 0;
    }}
    code {{
      font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
      font-size: 0.88em;
      background: var(--code-bg);
      padding: 2px 6px;
      border-radius: 4px;
      color: #0f172a;
    }}
    pre code {{
      display: block;
      padding: 14px 16px;
      overflow-x: auto;
    }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      margin: 18px 0 24px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13.5px;
      line-height: 1.45;
    }}
    th, td {{
      border: 1px solid var(--border);
      padding: 8px 10px;
      vertical-align: top;
    }}
    th {{
      background: #f1f5f9;
      font-weight: 700;
      color: #0f172a;
    }}
    tr:nth-child(even) td {{
      background: #f8fafc;
    }}
    .figure-box {{
      margin: 28px 0;
      padding: 14px;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      background: #ffffff;
      text-align: center;
    }}
    .figure-box svg {{
      max-width: 100%;
      height: auto;
    }}
    .math-display {{
      margin: 18px 0;
      overflow-x: auto;
      padding: 4px 0;
    }}
    @media print {{
      body {{ background: #fff; padding: 0; }}
      .nav-bar {{ display: none; }}
      main {{ box-shadow: none; border: none; padding: 12px 18px; max-width: 100%; }}
    }}
  </style>
</head>
<body>
  <div class="nav-bar">
    <a href="paper_draft.html" class="{paper_active}">Preprint Paper (paper_draft)</a>
    <a href="arxiv_2608_18261_comparison.html" class="{comp_active}">Line-by-Line arXiv:2608.18261 Audit</a>
  </div>
  <main>
{body}
  </main>
</body>
</html>
"""


def render_md_to_html(md_path: Path, out_path: Path, title: str, is_paper: bool) -> None:
    raw = md_path.read_text(encoding="utf-8")

    # Protect display math $$...$$ and inline math $...$ from markdown underscore/pipe mangling
    placeholders: dict[str, str] = {}
    counter = 0

    def _stash_display(m: re.Match) -> str:
        nonlocal counter
        key = f"@@MATHDISP{counter}@@"
        counter += 1
        placeholders[key] = f'<div class="math-display">$${m.group(1)}$$</div>'
        return key

    def _stash_inline(m: re.Match) -> str:
        nonlocal counter
        key = f"@@MATHINL{counter}@@"
        counter += 1
        placeholders[key] = f"${m.group(1)}$"
        return key

    # Do not match inside backtick code spans
    code_spans: dict[str, str] = {}
    c_idx = 0
    def _stash_code(m: re.Match) -> str:
        nonlocal c_idx
        key = f"@@CODESPAN{c_idx}@@"
        c_idx += 1
        code_spans[key] = m.group(0)
        return key

    protected = re.sub(r"`[^`\n]+`", _stash_code, raw)
    protected = re.sub(r"\$\$([\s\S]*?)\$\$", _stash_display, protected)
    protected = re.sub(r"(?<!\$)\$(?!\$)([^\$\n]+?)(?<!\$)\$(?!\$)", _stash_inline, protected)
    for k, v in code_spans.items():
        protected = protected.replace(k, v)

    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    html_body = md.render(protected)

    # Inline local SVG figures directly so images never fail to load
    def _inline_img(m: re.Match) -> str:
        alt, src = m.group(1), m.group(2)
        svg_path = (md_path.parent / src).resolve()
        if svg_path.exists() and svg_path.suffix.lower() == ".svg":
            svg_txt = svg_path.read_text(encoding="utf-8")
            return f'<div class="figure-box" role="img" aria-label="{alt}">{svg_txt}</div>'
        return m.group(0)

    html_body = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)"\s*/?></p>', lambda m: _inline_img_src_first(m, md_path), html_body)
    html_body = html_body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")

    for k, v in placeholders.items():
        html_body = html_body.replace(k, v)

    full_html = HTML_TEMPLATE.format(
        title=title,
        paper_active="active" if is_paper else "",
        comp_active="" if is_paper else "active",
        body=html_body,
    )
    out_path.write_text(full_html, encoding="utf-8")


def _inline_img_src_first(m: re.Match, md_path: Path) -> str:
    src, alt = m.group(1), m.group(2)
    svg_path = (md_path.parent / src).resolve()
    if svg_path.exists() and svg_path.suffix.lower() == ".svg":
        svg_txt = svg_path.read_text(encoding="utf-8")
        return f'<div class="figure-box" role="img" aria-label="{alt}">{svg_txt}</div>'
    return m.group(0)


def main() -> None:
    render_md_to_html(
        PAPER_DIR / "paper_draft.md",
        PAPER_DIR / "paper_draft.html",
        "Flash-Resident by Design — SSD-Native MoE Preprint",
        is_paper=True,
    )
    render_md_to_html(
        PAPER_DIR / "arxiv_2608_18261_comparison.md",
        PAPER_DIR / "arxiv_2608_18261_comparison.html",
        "Table-for-Table Audit Against arXiv:2608.18261v1",
        is_paper=False,
    )
    print("Built paper_draft.html and arxiv_2608_18261_comparison.html")


if __name__ == "__main__":
    main()
