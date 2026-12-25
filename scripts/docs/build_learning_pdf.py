#!/usr/bin/env python3
"""Build a polished PDF from docs/LEARNING_GUIDE.md using ReportLab.

The parser intentionally supports the guide's headings, paragraphs, lists,
tables and fenced code blocks. It is not a general-purpose Markdown renderer.
"""
from __future__ import annotations

import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "LEARNING_GUIDE.md"
OUTPUT = ROOT / "dist" / "JAX_Model_Inference_Benchmark_Learning_Guide.pdf"

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CoverTitleX", parent=styles["Title"], fontSize=25,
    leading=30, alignment=TA_CENTER, textColor=colors.HexColor("#16324F"), spaceAfter=12))
styles.add(ParagraphStyle(name="CoverSubX", parent=styles["Normal"], fontSize=11,
    leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#52677A")))
styles.add(ParagraphStyle(name="H1X", parent=styles["Heading1"], fontSize=17,
    leading=21, textColor=colors.HexColor("#16324F"), spaceBefore=12, spaceAfter=7))
styles.add(ParagraphStyle(name="H2X", parent=styles["Heading2"], fontSize=12,
    leading=15, textColor=colors.HexColor("#176B87"), spaceBefore=9, spaceAfter=5))
styles.add(ParagraphStyle(name="BodyX", parent=styles["BodyText"], fontSize=9,
    leading=13, spaceAfter=6))
styles.add(ParagraphStyle(name="SmallX", parent=styles["BodyText"], fontSize=7.5,
    leading=10, textColor=colors.HexColor("#607080")))
styles.add(ParagraphStyle(name="CodeX", fontName="Courier", fontSize=7.1,
    leading=9.3, backColor=colors.HexColor("#F1F4F7"), borderColor=colors.HexColor("#D5DEE5"),
    borderWidth=0.5, borderPadding=7, spaceBefore=4, spaceAfter=8))

def inline(text: str) -> str:
    text = escape(text)
    text = re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<u>\1</u> <font size='7'>[\2]</font>", text)
    return text

def footer(canvas, doc):
    canvas.saveState()
    w, _ = A4
    canvas.setStrokeColor(colors.HexColor("#D5DEE5"))
    canvas.line(18*mm, 15*mm, w-18*mm, 15*mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#607080"))
    canvas.drawString(18*mm, 10*mm, "JAX Model Inference Benchmark • Learning notebook")
    canvas.drawRightString(w-18*mm, 10*mm, f"Page {doc.page}")
    canvas.restoreState()

def build():
    text = SOURCE.read_text(encoding="utf-8").splitlines()
    story = [
        Spacer(1, 35*mm),
        Paragraph("JAX MODEL<br/>INFERENCE BENCHMARK", styles["CoverTitleX"]),
        Paragraph("A visual learning notebook", styles["CoverSubX"]),
        Spacer(1, 8*mm),
        Paragraph("Arrays • JIT compilation • execution timing • adversarial robustness • reproducibility",
                  styles["CoverSubX"]),
        Spacer(1, 20*mm),
        Paragraph("<b>Study purpose</b><br/>Understand the concepts behind the repository, learn how to read its implementation, and interpret its experimental evidence carefully.", styles["BodyX"]),
        Spacer(1, 5*mm),
        Paragraph("<b>Scope</b><br/>Educational material only. No universal JIT speedup, GPU performance, production security or certified robustness is claimed.", styles["BodyX"]),
        Spacer(1, 10*mm),
        Paragraph("Kapilesh-T / jax-model-inference-benchmark<br/>Generated from the version-controlled learning guide",
                  styles["CoverSubX"]),
        PageBreak(),
    ]
    paragraph_lines = []
    code_lines = []
    in_code = False
    in_table = False
    table_rows = []

    def flush_paragraph():
        nonlocal paragraph_lines
        if paragraph_lines:
            value = " ".join(s.strip() for s in paragraph_lines)
            story.append(Paragraph(inline(value), styles["BodyX"]))
            paragraph_lines = []

    def flush_table():
        nonlocal table_rows
        if table_rows:
            cells = [[Paragraph(inline(c.strip()), styles["BodyX"]) for c in row] for row in table_rows]
            tbl = Table(cells, repeatRows=1, hAlign="LEFT")
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#16324F")),
                ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#D5DEE5")),
                ("VALIGN", (0,0), (-1,-1), "TOP"),
                ("LEFTPADDING", (0,0), (-1,-1), 5), ("RIGHTPADDING", (0,0), (-1,-1), 5),
                ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4),
            ]))
            story.extend([tbl, Spacer(1, 5)])
            table_rows = []

    for raw in text:
        line = raw.rstrip()
        if line.startswith("```"):
            flush_paragraph()
            flush_table()
            if in_code:
                story.append(Preformatted("\n".join(code_lines), styles["CodeX"]))
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue
        if not line.strip():
            flush_paragraph()
            flush_table()
            continue
        if line.startswith("|") and line.endswith("|"):
            flush_paragraph()
            row = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-{3,}:?", c) for c in row):
                continue
            table_rows.append(row)
            continue
        flush_table()
        if line.startswith("# "):
            flush_paragraph()
            title = inline(line[2:])
            story.append(Paragraph(title, styles["H1X"]))
        elif line.startswith("## "):
            flush_paragraph()
            story.append(Paragraph(inline(line[3:]), styles["H2X"]))
        elif line.startswith(">"):
            flush_paragraph()
            story.append(Paragraph("<b>NOTE</b> — " + inline(line.lstrip("> ")), styles["BodyX"]))
        elif line.startswith("- ") or re.match(r"\d+\. ", line):
            flush_paragraph()
            content = re.sub(r"^(?:- |\d+\. )", "", line)
            story.append(Paragraph("• " + inline(content), styles["BodyX"]))
        elif line.startswith("!["):
            flush_paragraph()
            story.append(Paragraph("<i>[Architecture diagram is available in the online Markdown guide.]</i>", styles["SmallX"]))
        else:
            paragraph_lines.append(line)
    flush_paragraph()
    flush_table()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
        topMargin=17*mm, bottomMargin=22*mm, title="JAX Model Inference Benchmark Learning Notebook",
        author="Kapilesh T")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Created {OUTPUT} ({OUTPUT.stat().st_size} bytes)")

if __name__ == "__main__":
    build()
