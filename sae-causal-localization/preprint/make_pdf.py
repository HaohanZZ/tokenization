"""Render paper/PAPER.md to a publication-style PDF (preprint/PAPER.pdf) with fpdf2."""
import re
import sys
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
MD = ROOT / "paper" / "PAPER.md"
OUT = Path(__file__).resolve().parent / "PAPER.pdf"

# DejaVu fonts shipped with matplotlib (cover Latin + Greek + math symbols)
import matplotlib
FONT_DIR = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"


def inline(text: str) -> str:
    # links [text](url) -> text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # emoji not present in DejaVu fonts -> textual markers
    for a, b in (("✅", "[PASS]"), ("❌", "[NO]"), ("⚠️", "[WEAK]"), ("⚠", "[WEAK]"),
                 ("➖", "[N/A]"), ("→", "->")):
        text = text.replace(a, b)
    text = text.replace("**", "").replace("`", "")
    # single star italic markers (avoid math products): only remove if paired
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", text)
    text = text.replace("&", "&")
    return text.strip()


class PaperPDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, "Where Semantic Classes Fail: SAE Reconstruction Error, Data-Driven Causal Subsets, and a Mixture-of-Experts Test in Qwen3-1.7B and OLMoE-1B-7B", align="C")
        self.ln(8)

    def footer(self):
        self.set_y(-14)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, f"Page {self.page_no()} / {{nb}}", align="C")


def build():
    pdf = PaperPDF(format="A4")
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.add_font("DejaVu", "I", str(FONT_DIR / "DejaVuSans-Oblique.ttf"))
    pdf.add_font("DejaVu", "BI", str(FONT_DIR / "DejaVuSans-BoldOblique.ttf"))
    pdf.set_margins(20, 18, 20)
    pdf.set_auto_page_break(True, margin=18)
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_title("Where Semantic Classes Fail: SAE Reconstruction Error, Data-Driven Causal Subsets, and a Mixture-of-Experts Test in Qwen3-1.7B and OLMoE-1B-7B")
    pdf.set_author("HaohanZZ")
    pdf.set_subject("sparse autoencoders, interpretability, semantic grounding, attribution, causal intervention, Qwen3")
    pdf.set_keywords("SAE, causal localization, activation patching, feature attribution, mixture-of-experts, OLMoE, DeepSeekMoE, Qwen3")

    lines = MD.read_text(encoding="utf-8").splitlines()
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            pdf.ln(2.5)
            i += 1
            continue

        # image ![alt](path)
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if m:
            alt, rel = m.group(1), m.group(2)
            img = (ROOT / "paper" / rel).resolve()
            if img.exists():
                pdf.ln(3)
                w = 165
                x = (pdf.w - w) / 2
                pdf.image(str(img), x=x, w=w)
                pdf.ln(2)
            i += 1
            continue

        # horizontal rule
        if stripped == "---":
            pdf.ln(3)
            pdf.set_draw_color(180, 180, 180)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(4)
            i += 1
            continue

        # headings
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            text = inline(m.group(2))
            pdf.ln(2)
            if level == 1:
                pdf.set_font("DejaVu", "B", 17)
                pdf.multi_cell(0, 9.5, text, align="L")
                pdf.ln(2)
            elif level == 2:
                pdf.set_font("DejaVu", "B", 13.5)
                pdf.multi_cell(0, 7.5, text, align="L")
                pdf.ln(1.5)
            elif level == 3:
                pdf.set_font("DejaVu", "B", 11)
                pdf.multi_cell(0, 6.5, text, align="L")
                pdf.ln(1)
            else:
                pdf.set_font("DejaVu", "B", 10)
                pdf.multi_cell(0, 6, text, align="L")
                pdf.ln(0.5)
            i += 1
            continue

        # tables
        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines = []
            while i < n and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            rows = []
            for tl in table_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    continue
                rows.append([inline(c) for c in cells])
            if not rows:
                continue
            ncols = max(len(r) for r in rows)
            rows = [r + [""] * (ncols - len(r)) for r in rows]
            lh = 4.2
            if pdf.get_y() + len(rows) * (lh + 5) > pdf.h - pdf.b_margin:
                pdf.add_page()
            pdf.set_font("DejaVu", "", 7.4)
            pdf.set_draw_color(180, 180, 180)
            col_w = (pdf.w - pdf.l_margin - pdf.r_margin) / ncols
            for ri, r in enumerate(rows):
                if ri == 0:
                    pdf.set_font("DejaVu", "B", 7.4)
                    pdf.set_fill_color(238, 240, 244)
                else:
                    pdf.set_font("DejaVu", "", 7.4)
                    pdf.set_fill_color(255, 255, 255)
                # compute row height by wrapping each cell
                # draw each cell with multi_cell; track max height
                x0 = pdf.l_margin
                y0 = pdf.get_y()
                heights = []
                for ci, cell in enumerate(r):
                    pdf.set_xy(x0 + ci * col_w, y0)
                    pdf.multi_cell(col_w, lh, cell, border=0, align="L", fill=True)
                    heights.append(pdf.get_y() - y0)
                rh = max(heights) if heights else lh
                # borders
                pdf.set_xy(x0, y0)
                for ci in range(ncols):
                    pdf.rect(x0 + ci * col_w, y0, col_w, rh)
                pdf.set_xy(x0, y0 + rh)
            pdf.ln(3)
            continue

        # bullet list
        if re.match(r"^[-*]\s+", stripped):
            text = inline(re.sub(r"^[-*]\s+", "", stripped))
            pdf.set_font("DejaVu", "", 9.5)
            pdf.set_x(pdf.l_margin + 4)
            pdf.multi_cell(pdf.w - pdf.l_margin - pdf.r_margin - 4, 5.6, "•  " + text)
            pdf.ln(0.6)
            i += 1
            continue

        # numbered list
        m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m:
            text = inline(m.group(2))
            pdf.set_font("DejaVu", "", 8.6)
            pdf.set_x(pdf.l_margin + 4)
            pdf.multi_cell(pdf.w - pdf.l_margin - pdf.r_margin - 4, 5.2, f"{m.group(1)}.  {text}")
            pdf.ln(0.4)
            i += 1
            continue

        # blockquote
        if stripped.startswith(">"):
            text = inline(stripped.lstrip("> ").strip())
            pdf.set_font("DejaVu", "I", 9.5)
            pdf.set_text_color(80, 80, 80)
            pdf.set_x(pdf.l_margin + 4)
            pdf.multi_cell(pdf.w - pdf.l_margin - pdf.r_margin - 4, 5.6, text)
            pdf.set_text_color(0, 0, 0)
            pdf.ln(1)
            i += 1
            continue

        # paragraph: gather consecutive non-blank, non-special lines
        para = []
        while i < n:
            s = lines[i].strip()
            if (not s or s.startswith("#") or s.startswith("|") or s.startswith("![")
                    or s == "---" or re.match(r"^[-*]\s+", s) or re.match(r"^\d+\.\s+", s)
                    or s.startswith(">")):
                break
            para.append(s)
            i += 1
        text = inline(" ".join(para))
        if text:
            # Author line after title
            if text.startswith("HaohanZZ"):
                pdf.set_font("DejaVu", "", 11)
                pdf.multi_cell(0, 6.5, text, align="L")
                pdf.ln(1)
            else:
                pdf.set_font("DejaVu", "", 9.6)
                pdf.multi_cell(0, 5.7, text)
                pdf.ln(1.6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    print("PDF written:", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
