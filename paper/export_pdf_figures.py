"""Convert all 5 publication vector SVG figures in paper/figures/ into tightly
cropped single-page vector PDF figures inside paper/arxiv_submission/ (flat root
layout per arXiv pdflatex submission requirements).
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(r"C:\Users\karim\ssd_moe")
FIG_DIR = ROOT / "paper" / "figures"
OUT_DIR = ROOT / "paper" / "arxiv_submission"

BROWSERS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]


def find_browser() -> Path:
    for b in BROWSERS:
        if b.exists():
            return b
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found.")


def convert_svg_to_pdf(svg_path: Path, pdf_path: Path, browser: Path) -> None:
    svg_text = svg_path.read_text(encoding="utf-8")
    m = re.search(r'viewBox="\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*"', svg_text)
    if not m:
        raise ValueError(f"Missing viewBox in {svg_path}")
    w_px = float(m.group(1))
    h_px = float(m.group(2))
    # Convert CSS px (96 DPI) to inches so @page size is exact in Chromium print-to-pdf
    w_in = w_px / 96.0
    h_in = h_px / 96.0

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{
    size: {w_in:.6f}in {h_in:.6f}in;
    margin: 0;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    width: {w_px:.1f}px;
    height: {h_px:.1f}px;
    overflow: hidden;
    background: #ffffff;
  }}
  svg {{
    display: block;
    width: {w_px:.1f}px;
    height: {h_px:.1f}px;
  }}
</style>
</head>
<body>
{svg_text}
</body>
</html>
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_html = Path(tmpdir) / f"{svg_path.stem}.html"
        tmp_html.write_text(html, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={pdf_path}",
            tmp_html.as_uri(),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    if not pdf_path.exists() or pdf_path.stat().st_size < 1000:
        raise RuntimeError(f"Failed to produce valid PDF for {svg_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    browser = find_browser()
    svgs = sorted(FIG_DIR.glob("fig*.svg"))
    if len(svgs) != 5:
        raise RuntimeError(f"Expected 5 SVG figures in {FIG_DIR}, found {len(svgs)}")
    for svg_path in svgs:
        pdf_path = OUT_DIR / f"{svg_path.stem}.pdf"
        convert_svg_to_pdf(svg_path, pdf_path, browser)
        print(f"Exported {pdf_path.name} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
