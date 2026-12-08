"""
EarthScope AI — Automated Word (.docx), PDF (.pdf) & HTML Project Report Exporter
=================================================================================
Converts the complete EarthScope AI technical report (including exact image pixel
dimensions, satellite sensor & spectral band specifications, live API endpoints,
mathematical formulas, and embedded figures) into:
1. /Users/pratap/Desktop/EarthScope_AI/EarthScope_AI_Detailed_Project_Report.docx (Microsoft Word)
2. /Users/pratap/Desktop/EarthScope_AI/EarthScope_AI_Detailed_Project_Report.pdf  (Adobe PDF)
3. /Users/pratap/Desktop/EarthScope_AI/EarthScope_AI_Detailed_Project_Report.html (Styled HTML)
4. /Users/pratap/Desktop/EarthScope_AI/PROJECT_TECHNICAL_REPORT.md                (Markdown)
"""

import os
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    PageBreak,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(BASE_DIR, "PROJECT_TECHNICAL_REPORT.md")
DOCX_PATH = os.path.join(BASE_DIR, "EarthScope_AI_Detailed_Project_Report.docx")
PDF_PATH = os.path.join(BASE_DIR, "EarthScope_AI_Detailed_Project_Report.pdf")
HTML_PATH = os.path.join(BASE_DIR, "EarthScope_AI_Detailed_Project_Report.html")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")


def clean_md_inline(text: str) -> str:
    """Strips markdown bold/code/math delimiters for clean Word/PDF text rendering."""
    s = text.strip()
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    s = re.sub(r"`(.*?)`", r"\1", s)
    s = s.replace("$$", "").replace("$", "")
    s = s.replace(r"\lambda", "λ").replace(r"\mu", "μ").replace(r"\rho", "ρ")
    s = s.replace(r"\phi", "φ").replace(r"\Delta", "Δ").replace(r"\theta", "θ")
    s = s.replace(r"\pi", "π").replace(r"\varepsilon", "ε").replace(r"\sigma", "σ")
    s = s.replace(r"\beta", "β").replace(r"\times", "×").replace(r"\cdot", "·")
    s = s.replace(r"\ge", "≥").replace(r"\le", "≤").replace(r"\pm", "±")
    s = s.replace(r"\approx", "≈").replace(r"\rightarrow", "→").replace(r"\in", "∈")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{(.*?)\}", r"\1", s)
    return s


def parse_markdown_blocks(md_text: str) -> list:
    """Parses the markdown report into structured blocks (h1, h2, h3, table, bullet, math, para)."""
    lines = md_text.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip() or line.strip() == "---":
            i += 1
            continue

        if line.startswith("# "):
            blocks.append(("h1", clean_md_inline(line[2:])))
            i += 1
        elif line.startswith("## "):
            blocks.append(("h2", clean_md_inline(line[3:])))
            i += 1
        elif line.startswith("### "):
            blocks.append(("h3", clean_md_inline(line[4:])))
            i += 1
        elif line.strip().startswith("|"):
            table_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_str = lines[i].strip().strip("|")
                cells = [clean_md_inline(c) for c in row_str.split("|")]
                # Skip separator row like | :--- | :--- |
                if not all(set(c.replace(":", "").replace("-", "").strip()) == set() for c in cells):
                    table_rows.append(cells)
                i += 1
            if table_rows:
                blocks.append(("table", table_rows))
        elif line.lstrip().startswith(("- ", "* ")) or re.match(r"^\s*\d+\.\s+", line):
            blocks.append(("bullet", clean_md_inline(re.sub(r"^\s*([-*]|\d+\.)\s+", "", line))))
            i += 1
        elif line.strip().startswith("$$"):
            blocks.append(("math", clean_md_inline(line)))
            i += 1
        else:
            blocks.append(("para", clean_md_inline(line)))
            i += 1
    return blocks


def build_word_docx(blocks: list):
    """Generates the Microsoft Word (.docx) technical report with embedded figures."""
    doc = Document()

    # Configure page margins
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    for btype, content in blocks:
        if btype == "h1":
            h = doc.add_heading(content, level=0)
            h.alignment = WD_ALIGN_PARAGRAPH.LEFT
        elif btype == "h2":
            doc.add_heading(content, level=1)
        elif btype == "h3":
            doc.add_heading(content, level=2)
        elif btype == "para":
            p = doc.add_paragraph(content)
            p.paragraph_format.space_after = Pt(6)
        elif btype == "bullet":
            p = doc.add_paragraph(content, style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
        elif btype == "math":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(content)
            run.bold = True
            run.font.size = Pt(10.5)
            run.font.color.rgb = RGBColor(14, 116, 144)
        elif btype == "table":
            n_rows = len(content)
            n_cols = max(len(r) for r in content)
            tbl = doc.add_table(rows=n_rows, cols=n_cols)
            tbl.style = "Table Grid"
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            for r_idx, row_cells in enumerate(content):
                for c_idx, val in enumerate(row_cells):
                    if c_idx < n_cols:
                        cell = tbl.cell(r_idx, c_idx)
                        cell.text = val
                        for p in cell.paragraphs:
                            for run in p.runs:
                                run.font.size = Pt(8.5)
                                if r_idx == 0:
                                    run.bold = True
            doc.add_paragraph()

    # Append High-Resolution Figures at the end of the Word Document
    doc.add_page_break()
    doc.add_heading("7. Embedded High-Resolution Project Visualizations", level=1)

    img1 = os.path.join(OUTPUTS_DIR, "01_earth_time_machine_2016_2036.png")
    if os.path.exists(img1):
        doc.add_heading("Figure 1: Earth Time Machine (2016–2036) — 3385 × 2919 pixels (9.88 MP, 220 DPI)", level=2)
        doc.add_picture(img1, width=Inches(6.6))

    img2 = os.path.join(OUTPUTS_DIR, "02_satellite_multispectral_lulc_grid.png")
    if os.path.exists(img2):
        doc.add_heading("Figure 2: Multi-Spectral Satellite & LULC Grid — 3130 × 2379 pixels (7.45 MP, 220 DPI)", level=2)
        doc.add_picture(img2, width=Inches(6.6))

    doc.save(DOCX_PATH)
    print(f"[OK] Saved Microsoft Word Report -> {DOCX_PATH}")


def build_pdf_document(blocks: list):
    """Generates the Adobe PDF (.pdf) technical report with formatted tables and embedded figures."""
    pdf = SimpleDocTemplate(
        PDF_PATH,
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=40,
        bottomMargin=40,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#0284c7"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "DocH2",
        parent=styles["Heading2"],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=12,
        spaceAfter=6,
    )
    h3_style = ParagraphStyle(
        "DocH3",
        parent=styles["Heading3"],
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#0369a1"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["BodyText"],
        fontSize=9.2,
        leading=13,
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "DocBullet",
        parent=body_style,
        leftIndent=14,
        spaceAfter=3,
    )
    cell_style = ParagraphStyle(
        "TblCell",
        parent=styles["BodyText"],
        fontSize=7.5,
        leading=9.5,
    )
    header_cell_style = ParagraphStyle(
        "TblHeaderCell",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )

    def esc_xml(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    story = []
    usable_width = A4[0] - 72

    for btype, content in blocks:
        if btype == "h1":
            story.append(Paragraph(esc_xml(content), title_style))
        elif btype == "h2":
            story.append(Paragraph(esc_xml(content), h2_style))
        elif btype == "h3":
            story.append(Paragraph(esc_xml(content), h3_style))
        elif btype == "para" or btype == "math":
            story.append(Paragraph(esc_xml(content), body_style))
        elif btype == "bullet":
            story.append(Paragraph("• " + esc_xml(content), bullet_style))
        elif btype == "table":
            n_cols = max(len(r) for r in content)
            col_w = usable_width / float(n_cols)
            tbl_data = []
            for r_idx, row in enumerate(content):
                st = header_cell_style if r_idx == 0 else cell_style
                padded = (row + [""] * n_cols)[:n_cols]
                tbl_data.append([Paragraph(esc_xml(c), st) for c in padded])

            t = Table(tbl_data, colWidths=[col_w] * n_cols, repeatRows=1)
            t.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0284c7")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(t)
            story.append(Spacer(1, 8))

    # Append High-Resolution Figures to PDF
    story.append(PageBreak())
    story.append(Paragraph("7. Embedded High-Resolution Project Visualizations", h2_style))

    img1 = os.path.join(OUTPUTS_DIR, "01_earth_time_machine_2016_2036.png")
    if os.path.exists(img1):
        story.append(Paragraph("Figure 1: Earth Time Machine (2016–2036) — 3385 × 2919 pixels (9.88 MP, 220 DPI)", h3_style))
        story.append(RLImage(img1, width=6.8 * inch, height=5.8 * inch))
        story.append(Spacer(1, 12))

    img2 = os.path.join(OUTPUTS_DIR, "02_satellite_multispectral_lulc_grid.png")
    if os.path.exists(img2):
        story.append(Paragraph("Figure 2: Multi-Spectral Satellite & LULC Grid — 3130 × 2379 pixels (7.45 MP, 220 DPI)", h3_style))
        story.append(RLImage(img2, width=6.8 * inch, height=5.1 * inch))

    pdf.build(story)
    print(f"[OK] Saved Adobe PDF Report      -> {PDF_PATH}")


def build_html_document(blocks: list):
    """Generates a clean, print-ready styled HTML document in the project directory."""
    body_parts = []
    for btype, content in blocks:
        if btype == "h1":
            body_parts.append(f"<h1>{content}</h1>")
        elif btype == "h2":
            body_parts.append(f"<h2>{content}</h2>")
        elif btype == "h3":
            body_parts.append(f"<h3>{content}</h3>")
        elif btype == "para":
            body_parts.append(f"<p>{content}</p>")
        elif btype == "math":
            body_parts.append(f"<div class='math-box'>{content}</div>")
        elif btype == "bullet":
            body_parts.append(f"<li>{content}</li>")
        elif btype == "table":
            rows_html = []
            for r_idx, row in enumerate(content):
                tag = "th" if r_idx == 0 else "td"
                cells_html = "".join(f"<{tag}>{c}</{tag}>" for c in row)
                rows_html.append(f"<tr>{cells_html}</tr>")
            body_parts.append(f"<table>{''.join(rows_html)}</table>")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>EarthScope AI — Detailed Project Technical Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      max-width: 1080px; margin: 32px auto; padding: 0 24px;
      background: #0b1120; color: #f8fafc; line-height: 1.6;
    }}
    h1 {{ color: #38bdf8; border-bottom: 2px solid #0284c7; padding-bottom: 10px; }}
    h2 {{ color: #00f5d4; margin-top: 28px; border-left: 4px solid #38bdf8; padding-left: 10px; }}
    h3 {{ color: #7dd3fc; margin-top: 18px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 13.5px; }}
    th {{ background: #0284c7; color: #ffffff; text-align: left; padding: 9px 11px; border: 1px solid #334155; }}
    td {{ background: #111827; color: #e2e8f0; padding: 8px 11px; border: 1px solid #334155; vertical-align: top; }}
    li {{ margin: 5px 0 5px 20px; color: #cbd5e1; }}
    .math-box {{
      background: #1e293b; border: 1px solid #38bdf8; border-radius: 8px;
      padding: 10px 14px; margin: 10px 0; font-family: monospace; color: #38bdf8; font-weight: 700;
    }}
    .fig-card {{
      background: #111827; border: 1px solid #334155; border-radius: 12px;
      padding: 16px; margin: 20px 0; text-align: center;
    }}
    .fig-card img {{ max-width: 100%; border-radius: 8px; }}
  </style>
</head>
<body>
  {''.join(body_parts)}
  <h2>7. High-Resolution Project Visualizations</h2>
  <div class="fig-card">
    <h3>Figure 1: Earth Time Machine (2016–2036) — 3385 × 2919 px (9.88 MP, 220 DPI)</h3>
    <img src="outputs/01_earth_time_machine_2016_2036.png" alt="Earth Time Machine" />
  </div>
  <div class="fig-card">
    <h3>Figure 2: Multi-Spectral Satellite & LULC Grid — 3130 × 2379 px (7.45 MP, 220 DPI)</h3>
    <img src="outputs/02_satellite_multispectral_lulc_grid.png" alt="Satellite Grid" />
  </div>
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"[OK] Saved Styled HTML Report     -> {HTML_PATH}")


if __name__ == "__main__":
    with open(MD_PATH, "r", encoding="utf-8") as f:
        md_content = f.read()
    parsed_blocks = parse_markdown_blocks(md_content)
    build_word_docx(parsed_blocks)
    build_pdf_document(parsed_blocks)
    build_html_document(parsed_blocks)
