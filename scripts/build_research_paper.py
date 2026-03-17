from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


TITLE_PAGE_BREAK_MARKER = "## Abstract"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a DOCX research paper from markdown source")
    parser.add_argument(
        "--input",
        default="docs/research/stock_market_ml_research_paper.md",
        help="Markdown source path",
    )
    parser.add_argument(
        "--output",
        default="docs/research/Stock_Market_ML_Research_Paper.docx",
        help="Output DOCX path",
    )
    return parser.parse_args()


def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 2.0

    for style_name, size in [("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)]:
        style = document.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)


def add_title_page(document: Document, lines: list[str]) -> None:
    title = lines[0].removeprefix("# ").strip()
    metadata = [line.strip() for line in lines[1:] if line.strip()]

    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(title)
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(16)

    for line in metadata:
        p = document.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(line)
        run.font.name = "Times New Roman"
        run.font.size = Pt(12)

    document.add_page_break()


def flush_paragraph(document: Document, buffer: list[str]) -> None:
    if not buffer:
        return
    text = " ".join(part.strip() for part in buffer if part.strip()).strip()
    buffer.clear()
    if text:
        document.add_paragraph(text)


def build_docx(markdown_text: str, output_path: Path) -> int:
    document = Document()
    configure_document(document)

    lines = markdown_text.splitlines()
    try:
        abstract_index = lines.index(TITLE_PAGE_BREAK_MARKER)
    except ValueError as exc:
        raise ValueError(f"missing required marker: {TITLE_PAGE_BREAK_MARKER}") from exc

    add_title_page(document, lines[:abstract_index])

    paragraph_buffer: list[str] = []

    for raw_line in lines[abstract_index:]:
        stripped = raw_line.strip()

        if not stripped:
            flush_paragraph(document, paragraph_buffer)
            continue

        if stripped.startswith("## "):
            flush_paragraph(document, paragraph_buffer)
            document.add_heading(stripped[3:].strip(), level=1)
            continue

        if stripped.startswith("### "):
            flush_paragraph(document, paragraph_buffer)
            document.add_heading(stripped[4:].strip(), level=2)
            continue

        if re.match(r"^\d+\.\s", stripped):
            flush_paragraph(document, paragraph_buffer)
            item = re.sub(r"^\d+\.\s+", "", stripped)
            document.add_paragraph(item, style="List Number")
            continue

        if stripped.startswith("- "):
            flush_paragraph(document, paragraph_buffer)
            document.add_paragraph(stripped[2:].strip(), style="List Bullet")
            continue

        paragraph_buffer.append(stripped)

    flush_paragraph(document, paragraph_buffer)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    return len(markdown_text.split())


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    markdown_text = input_path.read_text(encoding="utf-8")
    word_count = build_docx(markdown_text, output_path)
    print(f"wrote {output_path} ({word_count} words)")


if __name__ == "__main__":
    main()
