"""
Post-process the pandoc output so report.docx follows the VDU report template
(docs/templates/reportTemplate-bachelor-EN-2021 (1).docx):

1. cover page: the template's cover (logo, title, supervisor/defended signature
   tables, "Kaunas, 2026") replaces everything pandoc put before the Abstract,
   in its own section without a page number, as in the template;
2. "CONTENT" table of contents directly after the cover (pandoc's TOC field,
   refreshed by Word when the document is opened);
   The CONTENT heading does not inherit the Heading 1 page break, which together
   with the section break left page 2 empty;
3. the metadata tables of the ABSTRACT and the Lithuanian SANTRAUKA are the
   template's borderless abstract table, filled with the labels and values
   written in report.adoc, the number of pages as a NUMPAGES field and the
   number of appendices counted; the cover gets the supervisor's name;
4. the other tables are bordered (Table Grid) with a bold, repeated header row
   and 10 pt text, and captions read "Table 1. Title" / "Figure 1. Title";
   paragraphs inside tables and figure paragraphs get no first-line indent and
   no full justification (the template's Normal style has both);
5. page numbers as in the template: the main part starts on a new page, CONTENT
   is page 1, and every page has the template's centred page number footer.

    uv run --with python-docx python apply_template.py report.docx
"""

import copy
import io
import sys
from pathlib import Path

import docx
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.text.run import Run

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "reportTemplate-bachelor-EN-2021 (1).docx"
SUPERVISOR = "lekt. Monika Briedienė"
ABSTRACT_HEADINGS = ("ABSTRACT", "SANTRAUKA")
PAGES_LABELS = ("number of pages", "puslapių skaičius")
APPENDIX_LABELS = ("number of appendices", "priedų skaičius")
TABLE_FONT_SIZE = Pt(10)
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def text(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t"))).strip()


def has_sectpr(el):
    return el.find(".//" + qn("w:sectPr")) is not None


def copy_with_relationships(el, src_part, dst_part):
    """Deep-copy a template element, re-creating the relationships its r:embed / r:id
    attributes point to in the destination document. Images are added as new image
    parts (relating the template's own part would clash with the destination's part
    names); header/footer references must be stripped before calling this."""
    new = copy.deepcopy(el)
    strip_header_footer_refs(new)
    remap = {}
    for node in new.iter():
        for attr, rid in list(node.attrib.items()):
            if not attr.startswith("{%s}" % R_NS):
                continue
            if rid not in remap:
                rel = src_part.rels[rid]
                if rel.is_external:
                    remap[rid] = dst_part.relate_to(rel.target_ref, rel.reltype, is_external=True)
                elif rel.reltype == RT.IMAGE:
                    remap[rid], _ = dst_part.get_or_add_image(io.BytesIO(rel.target_part.blob))
                else:
                    raise ValueError(f"unsupported template relationship {rel.reltype}")
            node.set(attr, remap[rid])
    return new


def cover_elements(template):
    """Template body elements up to and including the paragraph that ends the cover section."""
    out = []
    for el in template.element.body:
        out.append(el)
        if el.tag == qn("w:p") and has_sectpr(el):
            return out
    raise ValueError("template cover section break not found")


def strip_header_footer_refs(el):
    """The cover section keeps its page setup but no header/footer (no page number)."""
    for sect in el.iter(qn("w:sectPr")):
        for ref in list(sect):
            if ref.tag in (qn("w:headerReference"), qn("w:footerReference")):
                sect.remove(ref)


def template_abstract_table(template):
    seen_abstract = False
    for el in template.element.body:
        if el.tag == qn("w:p") and text(el).upper() == "ABSTRACT":
            seen_abstract = True
        elif seen_abstract and el.tag == qn("w:tbl"):
            return el
    raise ValueError("template abstract table not found")


def set_cell(cell, value=None, field=None):
    """Replace a cell's text (keeping the first run's formatting) with plain text or a field."""
    par = cell.paragraphs[0]
    runs = par.runs
    rpr = copy.deepcopy(runs[0]._r.rPr) if runs and runs[0]._r.rPr is not None else None
    for r in runs:
        r._r.getparent().remove(r._r)
    for extra in cell.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)

    def run(child):
        r = OxmlElement("w:r")
        if rpr is not None:
            r.append(copy.deepcopy(rpr))
        r.append(child)
        par._p.append(r)

    if field:
        begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin"); begin.set(qn("w:dirty"), "true")
        instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = f" {field} "
        sep = OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"), "separate")
        placeholder = OxmlElement("w:t"); placeholder.text = value or "1"
        end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
        for child in (begin, instr, sep, placeholder, end):
            run(child)
    else:
        t = OxmlElement("w:t"); t.text = value
        run(t)


def no_indent(par, align="left"):
    ppr = par.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr"); par.insert(0, ppr)
    ind = ppr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind"); ppr.append(ind)
    ind.set(qn("w:firstLine"), "0")
    if align and ppr.find(qn("w:jc")) is None:
        jc = OxmlElement("w:jc"); jc.set(qn("w:val"), align); ppr.append(jc)


def number_main_section_from_one(out, template):
    """Pandoc copies the template's *cover* section settings (continuous break, page
    numbering from 0, separate first-page footer, a default footer without page number)
    to the document's final section. As in the template, the main part starts on a new
    page, CONTENT is page 1, and every page has the centred page number footer of the
    template's main section."""
    body = out.element.body
    sect = body.find(qn("w:sectPr"))
    for child in list(sect):
        if child.tag in (qn("w:titlePg"), qn("w:type"), qn("w:pgNumType")):
            sect.remove(child)
    default_ref = None
    for ref in list(sect.findall(qn("w:footerReference"))):
        if ref.get(qn("w:type")) == "default":
            default_ref = ref
        else:
            sect.remove(ref)
    tpl_sect = template.element.body.find(qn("w:sectPr"))
    tpl_ref = next(r for r in tpl_sect.findall(qn("w:footerReference")) if r.get(qn("w:type")) == "default")
    tpl_footer = template.part.related_parts[tpl_ref.get(qn("r:id"))].element
    footer = out.part.related_parts[default_ref.get(qn("r:id"))].element
    for child in list(footer):
        footer.remove(child)
    for child in tpl_footer:
        footer.append(copy.deepcopy(child))
    kind = OxmlElement("w:type"); kind.set(qn("w:val"), "nextPage")
    pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1")
    # schema order: ... footnotePr, endnotePr, type, pgSz, pgMar, paperSrc, pgBorders, lnNumType, pgNumType, cols ...
    sect.find(qn("w:pgSz")).addprevious(kind)
    sect.find(qn("w:cols")).addprevious(pg)


def ensure_update_fields(document):
    settings = document.settings.element
    if settings.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true")
        settings.append(uf)


def style_id(document, name):
    for st in document.styles:
        if st.name == name:
            return st.style_id
    raise ValueError(f"style {name!r} not found")


def fill_cover_supervisor(cover_els):
    """Append the supervisor's degree and name after "Supervisor" in the cover's first table."""
    for el in cover_els:
        if el.tag != qn("w:tbl"):
            continue
        for t in el.iter(qn("w:t")):
            if (t.text or "").strip() == "Supervisor":
                t.text = t.text.rstrip() + " " + SUPERVISOR
                t.set(qn("xml:space"), "preserve")
                return
    raise ValueError("cover supervisor cell not found")


def disable_page_break_before(par):
    Paragraph(par, None).paragraph_format.page_break_before = False


def format_table(tbl, grid_style):
    """Bordered table with a bold, repeated header row and 10 pt text."""
    tblpr = tbl.find(qn("w:tblPr"))
    st = tblpr.find(qn("w:tblStyle"))
    if st is None:
        st = OxmlElement("w:tblStyle"); tblpr.insert(0, st)
    st.set(qn("w:val"), grid_style)
    rows = tbl.findall(qn("w:tr"))
    header = None
    if rows:
        trpr = rows[0].find(qn("w:trPr"))
        if trpr is not None and trpr.find(qn("w:tblHeader")) is not None:
            header = rows[0]
    for tr in rows:
        trpr = tr.find(qn("w:trPr"))
        if trpr is None:
            trpr = OxmlElement("w:trPr"); tr.insert(0, trpr)
        if trpr.find(qn("w:cantSplit")) is None:
            trpr.insert(0, OxmlElement("w:cantSplit"))  # first in CT_TrPr's choice group
        for r in tr.iter(qn("w:r")):
            run = Run(r, None)
            run.font.size = TABLE_FONT_SIZE
            if tr is header:
                run.font.bold = True


def caption_separator(par):
    """Pandoc writes "Table 1: Title"; VDU reports use "Table 1. Title"."""
    seen_field = False
    for child in par:
        if child.tag == qn("w:fldSimple"):
            seen_field = True
        elif seen_field and child.tag == qn("w:r"):
            t = child.find(qn("w:t"))
            if t is not None and t.text and t.text.startswith(":"):
                t.text = "." + t.text[1:]
            return


def keep_with_next(par):
    Paragraph(par, None).paragraph_format.keep_with_next = True


def replace_abstract_table(out, template, heading, n_appendices):
    """Swap the metadata table after `heading` for the template's abstract table,
    filled with the labels and values of the table written in report.adoc."""
    body = out.element.body
    head = next((el for el in body if el.tag == qn("w:p") and text(el).upper() == heading), None)
    if head is None:
        return None
    sib = head.getnext()
    while sib is not None and sib.tag != qn("w:tbl"):
        sib = sib.getnext()
    if sib is None:
        return None
    src_rows = [[c.text.strip() for c in row.cells] for row in Table(sib, out._body).rows]
    tbl = copy_with_relationships(template_abstract_table(template), template.part, out.part)
    sib.addprevious(tbl)
    body.remove(sib)
    rows = Table(tbl, out._body).rows
    if len(rows) != len(src_rows):
        raise ValueError(f"{heading}: {len(src_rows)} rows in report.adoc, {len(rows)} in the template")
    for row, (label, value) in zip(rows, src_rows):
        set_cell(row.cells[0], value=label)
        if label.lower() in PAGES_LABELS:
            set_cell(row.cells[-1], value="?", field="NUMPAGES")
        elif label.lower() in APPENDIX_LABELS:
            set_cell(row.cells[-1], value=str(n_appendices))
        else:
            set_cell(row.cells[-1], value=value)
    return tbl


def main(path):
    out = docx.Document(path)
    template = docx.Document(TEMPLATE)
    body = out.element.body
    children = list(body)

    abstract_idx = next(i for i, el in enumerate(children)
                        if el.tag == qn("w:p") and text(el).upper() == "ABSTRACT")
    toc = next((el for el in children[:abstract_idx] if el.tag == qn("w:sdt")), None)
    for el in children[:abstract_idx]:
        body.remove(el)

    # 1-2. cover section, then the CONTENT page
    anchor = children[abstract_idx]
    new_front = [copy_with_relationships(el, template.part, out.part) for el in cover_elements(template)]
    fill_cover_supervisor(new_front)
    if toc is not None:
        toc_heading = next(toc.iter(qn("w:p")), None)
        if toc_heading is not None:
            disable_page_break_before(toc_heading)
        new_front.append(toc)
    for el in new_front:
        anchor.addprevious(el)

    # 3. abstract tables (English and Lithuanian) from the template
    n_appendices = sum(1 for p in out.paragraphs
                       if p.style is not None and p.style.name == "Heading 1"
                       and p.text.strip().upper().startswith("APPENDIX"))
    meta_tables = {t for h in ABSTRACT_HEADINGS
                   if (t := replace_abstract_table(out, template, h, n_appendices)) is not None}

    # 4. bordered tables, caption format, no first-line indent / justification
    #    in table cells and figure paragraphs
    grid = style_id(out, "Table Grid")
    skip = set(new_front) | meta_tables
    for el in body:
        if el in skip:
            continue
        if el.tag == qn("w:tbl"):
            format_table(el, grid)
            for par in el.iter(qn("w:p")):
                no_indent(par)
                Paragraph(par, None).paragraph_format.line_spacing = 1.0
            after = el.getnext()
            while after is not None and after.tag in (qn("w:bookmarkStart"), qn("w:bookmarkEnd")):
                after = after.getnext()
            if after is not None and after.tag == qn("w:p"):
                Paragraph(after, None).paragraph_format.space_before = Pt(6)
        elif el.tag == qn("w:p"):
            ppr = el.find(qn("w:pPr"))
            pstyle = ppr.find(qn("w:pStyle")) if ppr is not None else None
            if pstyle is not None and pstyle.get(qn("w:val")) in ("TableCaption", "ImageCaption"):
                caption_separator(el)
                no_indent(el)
                if pstyle.get(qn("w:val")) == "TableCaption":
                    keep_with_next(el)
            if el.find(".//" + qn("w:drawing")) is not None:
                no_indent(el, align="center")

    number_main_section_from_one(out, template)
    ensure_update_fields(out)
    out.save(path)
    print(f"applied template to {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "report.docx")
