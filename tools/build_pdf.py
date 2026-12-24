"""Dựng lại BAO_CAO_DOT_CUOI.pdf và BAO_CAO_TOM_TAT.pdf từ file .md trong docs/bao-cao/.

Cách chạy (cần Microsoft Edge hoặc Chrome, và `pip install markdown`):
    python tools/build_pdf.py

Markdown -> HTML (CSS in ấn) -> PDF bằng Edge headless. CSS giữ nguyên dòng bảng
trong một trang, lặp tiêu đề bảng, không để tiêu đề mục rơi cuối trang, và đặt
tên dự án ở đầu mỗi trang của cả hai báo cáo.
"""
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parents[1] / "docs" / "bao-cao"
PROJECT = "M35 · Hard Example Fine-Tuning trên BDD100K"
REPORTS = {
    "BAO_CAO_DOT_CUOI": "Báo cáo chi tiết đợt cuối",
    "BAO_CAO_TOM_TAT": "Báo cáo tóm tắt đợt cuối",
}

CSS = """
@page {
  size: A4;
  margin: 20mm 17mm 18mm 17mm;
  @top-left { content: "%(project)s"; font: 8pt "Segoe UI", Arial, sans-serif; color: #777; }
  @top-right { content: "%(kind)s"; font: 8pt "Segoe UI", Arial, sans-serif; color: #777; }
  @bottom-center { content: counter(page) " / " counter(pages); font: 8pt "Segoe UI", Arial, sans-serif; color: #777; }
}
@page :first { @top-left { content: none; } @top-right { content: none; } }
html { font: 10.5pt/1.5 "Segoe UI", Calibri, Arial, sans-serif; color: #1a1a1a; }
body { margin: 0; }
h1 { font-size: 20pt; line-height: 1.25; margin: 0 0 6pt; color: #0b3d63; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; color: #0b3d63; border-bottom: 1px solid #c9d6e2; padding-bottom: 2pt; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; color: #0b3d63; }
h4 { font-size: 10.5pt; margin: 10pt 0 3pt; }
h1, h2, h3, h4 { break-after: avoid; break-inside: avoid; }
p { margin: 0 0 6pt; orphans: 3; widows: 3; }
ul, ol { margin: 0 0 6pt; padding-left: 20pt; }
li { margin: 0 0 2pt; orphans: 2; widows: 2; }
li > p { margin: 0 0 2pt; }
hr { border: 0; border-top: 1px solid #ccc; margin: 10pt 0; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f3f3f3; padding: 0 2px; }
pre { font-size: 8.5pt; background: #f6f6f6; padding: 6pt; white-space: pre-wrap; break-inside: avoid; }
blockquote { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid #5b8db8; background: #f2f6fa; break-inside: avoid; }
blockquote p { margin: 0 0 3pt; }
table { border-collapse: collapse; width: 100%%; margin: 4pt 0 10pt; font-size: 9pt; line-height: 1.35; }
thead { display: table-header-group; }
tr, td, th { break-inside: avoid; page-break-inside: avoid; }
th { background: #e8eef4; text-align: left; font-weight: 600; }
th, td { border: 1px solid #c3ccd5; padding: 3pt 5pt; vertical-align: top; }
td, th { overflow-wrap: normal; word-break: normal; hyphens: manual; }
/* Bảng nhiều cột: chữ nhỏ hơn để số không bị bẻ giữa chừng. */
table.wide { font-size: 7.8pt; }
table.wide th, table.wide td { padding: 2pt 3pt; }
td.num { white-space: nowrap; }
/* Đoạn dẫn ngắn ngay trước bảng/hình/danh sách không bị bỏ lại cuối trang. */
p:has(+ table), p:has(+ figure), p:has(+ ul), p:has(+ ol), p:has(+ blockquote) { break-after: avoid; }
figure { margin: 6pt 0 10pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%%; max-height: 205mm; }
figcaption { font-size: 8.5pt; color: #555; margin-top: 3pt; text-align: center; }
.subtitle { color: #333; }
"""


def md_to_html(text: str) -> str:
    # Cú pháp pandoc {width=95%} sau ảnh -> thuộc tính style.
    text = re.sub(r"(!\[[^\]]*\]\([^)]*\))\{width=([\d.]+%)\}", r'\1{: style="width:\2"}', text)
    # Danh sách đánh số / gạch đầu dòng ngay sau một dòng chữ cần dòng trống, nếu không
    # trình chuyển đổi gộp cả danh sách vào đoạn trước.
    text = re.sub(r"(?m)^(?!\s*[-*+] |\s*\d+\. |\s*$|\s*[|>#])(.+)\n(?=\s*(?:[-*+]|\d+\.) )", r"\1\n\n", text)
    body = markdown.markdown(
        text,
        extensions=["tables", "attr_list", "sane_lists", "md_in_html"],
        output_format="html5",
    )
    # Ảnh đứng một mình -> figure có chú thích lấy từ alt.
    def fig(m):
        img = m.group(1)
        alt = re.search(r'alt="([^"]*)"', img)
        cap = f"<figcaption>{alt.group(1)}</figcaption>" if alt and alt.group(1) else ""
        return f"<figure>{img}{cap}</figure>"

    body = re.sub(r"<p>\s*(<img [^>]*>)\s*</p>", fig, body)

    # Bảng từ 8 cột trở lên -> class wide; ô chỉ chứa số -> không xuống dòng.
    def table(m):
        t = m.group(0)
        head = re.search(r"<tr>(.*?)</tr>", t, re.S)
        ncol = len(re.findall(r"<th", head.group(1))) if head else 0
        if ncol >= 8:
            t = t.replace("<table>", '<table class="wide">', 1)
        return re.sub(r'<td([^>]*)>(\s*(?:<strong>)?[−+\-–~≈×]?[\d.,%+×\s()−–/]+(?:</strong>)?\s*)</td>',
                      r'<td\1 class="num">\2</td>', t)

    body = re.sub(r"<table>.*?</table>", table, body, flags=re.S)
    return body


def find_browser() -> str:
    for p in [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge") or "",
        shutil.which("chromium") or "",
        shutil.which("google-chrome") or "",
    ]:
        if p and os.path.exists(p):
            return p
    sys.exit("Không tìm thấy Edge/Chrome để in PDF.")


def build(stem: str, kind: str, browser: str) -> None:
    src = HERE / f"{stem}.md"
    body = md_to_html(src.read_text(encoding="utf-8"))
    css = CSS % {"project": PROJECT, "kind": kind}
    doc = (
        "<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'>"
        f"<title>{html.escape(PROJECT)} · {html.escape(kind)}</title>"
        f"<style>{css}</style></head><body>{body}</body></html>"
    )
    tmp_html = HERE / f".{stem}.print.html"  # cùng thư mục để đường dẫn ảnh img/ còn đúng
    tmp_html.write_text(doc, encoding="utf-8")
    out = HERE / f"{stem}.pdf"
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run(
            [
                browser, "--headless", "--disable-gpu", "--no-first-run",
                f"--user-data-dir={prof}", "--no-pdf-header-footer",
                "--allow-file-access-from-files", f"--print-to-pdf={out}",
                tmp_html.as_uri(),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180,
        )
    tmp_html.unlink()
    print(f"{out.name}: {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    b = find_browser()
    for stem, kind in REPORTS.items():
        build(stem, kind, b)
