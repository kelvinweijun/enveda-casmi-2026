"""Export an editable manuscript, tables and references from the rendered Markdown."""
from pathlib import Path
import re
from docx import Document
from docx.shared import Pt, Inches,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH

root=Path(__file__).resolve().parent
s=(root/'manuscript.md').read_text(encoding='utf-8')
doc=Document()
sec=doc.sections[0]
sec.left_margin=sec.right_margin=Inches(.97)
sec.top_margin=sec.bottom_margin=Inches(.87)
sec.page_width=Inches(8.5)
sec.page_height=Inches(11.5)
base=doc.styles['Normal']
base.font.name='Georgia'
base.font.size=Pt(10.5)
base.font.color.rgb=RGBColor.from_string('16293B')
base.paragraph_format.line_spacing=1.21
base.paragraph_format.space_after=Pt(8)
for k,fs in [('Heading 1',17),('Heading 2',13),('Title',24)]:
    style=doc.styles[k]
    style.font.name='Calibri'
    style.font.bold=True
    style.font.color.rgb=RGBColor.from_string('006E67' if k=='Heading 2' else '122C43')
    style.font.size=Pt(fs)
    style.paragraph_format.space_before=Pt(6)
    style.paragraph_format.space_after=Pt(5)
header=sec.header.paragraphs[0]
run=header.add_run('TENSORHYDRA    /    PREPRINT    •    VERSION 2')
run.bold=True
run.font.name='Calibri'
run.font.size=Pt(9)
run.font.color.rgb=RGBColor.from_string('006E67')
ft=sec.footer.paragraphs[0]
ft.alignment=WD_ALIGN_PARAGRAPH.RIGHT
ft.add_run('MS/MS RETRIEVAL     /     ').font.size=Pt(8)
field=OxmlElement('w:fldSimple')
field.set(qn('w:instr'),'PAGE')
ft._p.append(field)
doc.core_properties.author='tensorhydra'
doc.core_properties.title=s.splitlines()[0][2:]
doc.core_properties.last_modified_by='tensorhydra'
for page,page_text in enumerate(s.strip().split('\n\n---\n\n')):
    for ix,b in enumerate(page_text.split('\n\n')):
        if b.startswith('#'):
            h,t=b.split(' ',1)
            p=doc.add_heading(t,level=len(h)-1)
            if ix==0 and page:p.paragraph_format.page_break_before=True
        elif b.startswith('|'):
            rows=[r[1:-1].split('|') for r in b.splitlines()]
            del rows[1]
            tab=doc.add_table(rows=0,cols=len(rows[0]))
            weights=[max(len(t.strip()) for t in col)**.7+2 for col in zip(*rows)]
            tab.autofit=False
            for col,v in zip(tab.columns,weights):col.width=Inches(6.55*v/sum(weights))
            for i,row in enumerate(rows):
                rr=tab.add_row()
                rr._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
                if i==0:rr._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
                for j,(cell,t) in enumerate(zip(rr.cells,row)):
                    shade=OxmlElement('w:shd')
                    shade.set(qn('w:fill'),'122C43' if not i else ('EAF4F3' if i%2 else 'F7F9FA'))
                    cell._tc.get_or_add_tcPr().append(shade)
                    p=cell.paragraphs[0]
                    p.paragraph_format.space_after=p.paragraph_format.space_before=Pt(2.2)
                    p.paragraph_format.line_spacing=1
                    p.paragraph_format.keep_with_next=True
                    if j:p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
                    run=p.add_run(t.strip())
                    run.font.name='Calibri'
                    run.font.size=Pt(9.7)
                    run.bold=not i
                    if not i:run.font.color.rgb=RGBColor.from_string('FFFFFF')
        elif b.startswith('!['):
            p=doc.add_paragraph()
            p.paragraph_format.keep_with_next=True
            p.add_run().add_picture(str(root/b.split('(')[1][:-1]),width=Inches(6.52))
        else:
            caption=b.startswith('*')
            ref=bool(re.match(r'^\d+\. ',b))
            if b.startswith('>'):b=b.replace('> ','')
            b=re.sub(r'\[([^]]+)\]\((https?://[^)]+)\)',r'\1 (\2)',b.strip('*'))
            p=doc.add_paragraph()
            run=p.add_run(b)
            if caption or ref:
                run.font.name='Calibri'
                run.font.size=Pt(9.6 if caption else 9.2)
                run.italic=caption
                p.paragraph_format.line_spacing=1.06
                p.paragraph_format.keep_together=True
            if ref:
                p.paragraph_format.left_indent=Inches(.18)
                p.paragraph_format.first_line_indent=Inches(-.18)
for paragraph in doc.paragraphs:
    if paragraph.paragraph_format.page_break_before:break
    paragraph.paragraph_format.space_after=Pt(4)
    paragraph.paragraph_format.space_before=Pt(0)
    paragraph.paragraph_format.line_spacing=1.04
reduce_spacing=False
for paragraph in doc.paragraphs:
    if paragraph.text.startswith('6   Frozen MIST'):
        reduce_spacing=True
    elif paragraph.text.startswith('7   Public replication'):
        break
    elif not reduce_spacing:
        continue
    paragraph.paragraph_format.space_after=Pt(5)
    paragraph.paragraph_format.line_spacing=1.1
doc.save(root/'output/spectrum-centering.docx')
