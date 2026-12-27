"""Render the manuscript and vector charts. Run from this folder with ReportLab."""
import os,csv,re,html
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'/'pdf'
OUT.mkdir(parents=True,exist_ok=True)
F=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
if (F/'georgia.ttf').exists():
    styles=('georgia','georgiab','calibri','calibrib','calibrii')
else:
    F=Path('/usr/share/fonts/truetype/liberation2')
    styles=('LiberationSerif-Regular','LiberationSerif-Bold','LiberationSans-Regular',
            'LiberationSans-Bold','LiberationSans-Italic')
for tag,filename in zip(('Book','Strong','Sans','Label','Note'),styles):
    fm.registerFont(TTFont(tag,str(F/(filename+'.ttf'))))

paper=(ROOT/'manuscript.md').read_text(encoding='utf8').strip()
pages=paper.split('\n\n---\n\n')
W,H=612,828
L,R=57,555
width=R-L
ink='#16293B'
teal='#006E67'
rust='#A84621'
gray='#445C6F'
pale='#EAF4F3'
rule='#C5D4D8'
navy='#122C43'
pdf=canvas.Canvas(str(OUT/'spectrum-centering.pdf'),pagesize=(W,H),invariant=1)
pdf.setTitle(paper.splitlines()[0][2:])
pdf.setAuthor('tensorhydra')
pdf.setSubject('Controlled isomer discrimination and score centering in tandem mass spectra')

def label(x,y,t,size=10,font='Sans',color=ink,align='left'):
    pdf.setFillColor(HexColor(color))
    pdf.setFont(font,size)
    getattr(pdf,{'left':'drawString','right':'drawRightString','center':'drawCentredString'}[align])(x,y,t)

def line(x,y,a,b,col=rule,wt=.55):
    pdf.setStrokeColor(HexColor(col))
    pdf.setLineWidth(wt)
    pdf.line(x,y,a,b)

def rect(x,y,w,h,col):
    pdf.setFillColor(HexColor(col))
    pdf.rect(x,y,w,h,stroke=0,fill=1)

def pt(x,y,r,col,square=False):
    if square:rect(x-r,y-r,r*2,r*2,col)
    else:
        pdf.setFillColor(HexColor(col))
        pdf.circle(x,y,r,fill=1,stroke=0)

def read_table(name):
    with open(ROOT/'results'/name,encoding='utf8') as h:
        return {(r['panel'],r['arm'],r['measure']):[float(r[k])*100 for k in ('estimate','lower','upper')]
                for r in csv.DictReader(h)}

data=read_table('estimates.csv')
for k in 'AB':data.update(read_table(k+'_pairwise.csv'))

def accuracy(y):
    xmin,xmax=L+120,R-132
    def axis(v):return xmin+(v-50)/16*(xmax-xmin)
    pt(L+4,y-9,3,gray,True)
    label(L+13,y-12,'Raw',10,'Label',gray)
    pt(L+53,y-9,3,teal)
    label(L+62,y-12,'Centered',10,'Label',teal)
    label((xmin+xmax)/2,y-12,'Accuracy (%)',10,'Label',gray,'center')
    label(R,y-12,'Gain in pp  [95% interval]',10,'Label',gray,'right')
    for t in (50,54,58,62,66):
        x=axis(t)
        line(x,y-22,x,y-93,rule,.65)
        label(x,y-105,str(t),9.2,'Sans',gray,'center')
    for i,panel in enumerate('AB'):
        v=y-43-35*i
        label(L,v-3,['timsTOF','Orbitrap'][i],11.3,'Label')
        a=data[panel,'neither','raw'][0]
        b=data[panel,'neither','corrected'][0]
        c,l,h=data[panel,'neither','change']
        line(axis(a),v,axis(b),v,teal,1.8)
        pt(axis(a),v,3.1,gray,True)
        pt(axis(b),v,3.5,teal)
        label(axis(a)-8,v-3.3,f'{a:.2f}',10.1,'Label',gray,'right')
        label(axis(b)+8,v-3.3,f'{b:.2f}',10.1,'Label',teal)
        label(R,v-3.3,f'+{c:.2f}  [{l:.2f}, {h:.2f}]',10.6,'Label',teal,'right')

def forest(y):
    xmin=L+144
    axis=lambda x:xmin+(x+1)*17.5
    label(L,y-10,'Evaluation',10,'Label',gray)
    label((xmin+axis(11))/2,y-10,'Change in accuracy (pp)',10,'Label',gray,'center')
    for a,col,t,i in [(R-94,teal,'timsTOF',0),(R-36,rust,'Orbitrap',1)]:
        pt(a-18,y-7,2.3,col,i)
        label(a+4,y-10,t,9.5,'Label',col,'center')
    for t in (0,2,4,6,8,10):
        x=axis(t)
        line(x,y-17,x,y-178,gray if t==0 else rule,1 if t==0 else .5)
        label(x,y-191,str(t),9,'Sans',gray,'center')
    for i,(key,title) in enumerate(zip(['neither','pairwise','scaffold','transfer','fpnet','graphnet','cosine'],
                    ['Fingerprint MLP','Pairwise MLP','Unseen scaffolds','Cross-source transfer','Archived FPNet','Archived GraphNet','Library cosine'])):
        base=y-29-i*23
        label(L,base-3,title,10.4,'Sans')
        for j,panel in enumerate('AB'):
            v=base+3.5-7*j
            c=[teal,rust][j]
            a,b,d=data[panel,key,'change']
            line(axis(b),v,axis(d),v,c,1.4)
            for t in [b,d]:line(axis(t),v-1.9,axis(t),v+1.9,c,1)
            pt(axis(a),v,2.55,c,j)
            label(R-90+58*j,base-3,f'{a:+.2f}'.replace('-','−'),10.1,'Label',c,'center')

def frozen(y):
    main=read_table('frozen.csv')
    runs=read_table('runtime.csv')
    tests=[('Original pairs, CPU','original_screened','cpu_change'),
           ('Original pairs, GPU','original_screened','change'),
           ('Additional pairs, GPU','additional_screened','change'),
           ('All screened pairs, GPU','common_screened_ice','change')]
    rect(L,y-125,width,24,pale)
    for i,(name,arm,k) in enumerate(tests):
        label(L+4,y-44-i*24,name,10.4,'Label' if i==3 else 'Sans',ink)
    for idx,lab in enumerate('AB'):
        start=L+132+idx*187
        c=teal if idx==0 else rust
        label(start+80,y-12,('A   timsTOF','B   Orbitrap')[idx],11,'Label',c,'center')
        def x(t):return start+7+(t+.5)*106
        for val in (-.5,0,.5):
            line(x(val),y-21,x(val),y-126,gray if val==0 else rule,1 if val==0 else .6)
            label(x(val),y-138,str(val).replace('-','−'),9,'Sans',gray,'center')
        for i,(_,arm,k) in enumerate(tests):
            mean,lo,hi=(main if i==3 else runs)[lab,arm,k]
            assert -.5<=lo<=mean<=hi<=.8
            v=y-40-24*i
            line(x(lo),v,x(hi),v,c,1.45)
            for end in (lo,hi):line(x(end),v-3,x(end),v+3,c,.9)
            pt(x(mean),v,3,c,idx)
            label(start+177,v-3.5,format(mean,'+.2f').replace('-','−'),10,'Label',c,'right')
    label((L+R)/2,y-155,'Change in accuracy (percentage points)',10,'Label',gray,'center')

def curves(y):
    steps=['72','168','480','768']
    for j,key in enumerate('ABCD'):
        x0=L+27+j*124
        label(x0+39,y-11,['A   timsTOF','B   Orbitrap','C   Orbitrap','D   QTOF'][j],10.6,'Label',navy,'center')
        source=read_table('curve_'+key+'.csv')
        def vert(z):return y-121+7*z
        for t in [-4,0,4,8,12]:
            line(x0-5,vert(t),x0+85,vert(t),gray if t==0 else rule)
            if j==0:label(x0-9,vert(t)-2.5,str(t),8.9,'Sans',gray,'right')
        c=teal if j<2 else rust
        for i,step in enumerate(steps):
            x=x0+i*26.5
            z,lo,hi=source[key,step,'change']
            if i:line(x-26.5,v,x,vert(z),c,1.3)
            v=vert(z)
            line(x,vert(lo),x,vert(hi),c,1)
            for h in (lo,hi):line(x-2.5,vert(h),x+2.5,vert(h),c)
            pt(x,v,2.9,c,j>=2)
            label(x,y-168,step,8.7,'Sans',gray,'center')
    label((L+R)/2,y-184,'Optimizer updates',10,'Label',gray,'center')

def table(block,y,scale,draw):
    rows=[[s.strip() for s in row[1:-1].split('|')] for row in block.splitlines()]
    rows.pop(1)
    size=10.4*scale
    ht=18.6*scale
    widths=[max(fm.stringWidth(v,'Label',size) for v in col)+18 for col in zip(*rows)]
    assert sum(widths)<=width,(sum(widths),rows[0])
    delta=(width-sum(widths))/len(widths)
    if draw:
        for i,row in enumerate(rows):
            top=y-i*ht
            rect(L,top-ht,width,ht,navy if i==0 else (pale if i%2==0 else '#F7F9FA'))
            left=L
            for j,s in enumerate(row):
                right=left+widths[j]+delta
                label(right-10 if j else left+10,top-ht*.68,s,size,'Label' if not i else 'Sans',
                      '#FFFFFF' if not i else ink,'right' if j else 'left')
                left=right
        line(L,y-ht*len(rows),R,y-ht*len(rows))
    return y-ht*len(rows)-6

def running(i):
    label(L,H-34,'TENSORHYDRA    /    PREPRINT    •    VERSION 2',9.4,'Label',teal)
    label(R,H-34,'TANDEM MASS SPECTROMETRY',9.4,'Label',gray,'right')
    line(L,H-43,R,H-43,rule,.75)
    line(L,42,R,42)
    label(L,25,'SCORE CENTERING IN MS/MS RETRIEVAL',8.9,'Label',gray)
    label(R,25,f'{i:02d}   /   {len(pages):02d}',9,'Label',teal,'right')

def layout(content,i,scale,draw=False):
    y=H-58
    for ix,b in enumerate(content.split('\n\n')):
        if not b:continue
        if b.startswith('|'):
            y=table(b,y,scale,draw)
            continue
        if b.startswith('!['):
            if 'frozen.png' in b:
                if draw:frozen(y)
                y-=163
                continue
            if 'curves.png' in b:
                if draw:curves(y)
                y-=192
                continue
            first='accuracy' in b
            if draw:(accuracy if first else forest)(y)
            y-=113 if first else 198
            continue
        if b.startswith('>'):
            if draw:
                rect(L,y-52,width,52,pale)
                line(L,y,L,y-52,teal,2.5)
                for j,s in enumerate(b.splitlines()):
                    parts=re.split(' {3,}',s[2:])
                    for x,t in zip([L+14,L+214],parts):label(x,y-19-j*19,t,10.7,'Book',navy)
            y-=63
            continue
        cap=b.startswith('*')
        ref=bool(re.match(r'^[0-9]+\. ',b))
        s=html.escape(b)
        font,size,color,after='Book',10.9,ink,10
        if b.startswith('# '):
            s=s[2:].replace(' isomer discrimination','<br/>isomer discrimination').replace(' neural MS/MS retrieval','<br/>neural MS/MS retrieval')
            font,size,color,after='Strong',24.2,navy,16
        elif b.startswith('## '):
            s=s[3:]
            font,size,color,after='Strong',18.6,navy,13
            if i==1:font,size,color,after='Label',14,teal,5
        elif b.startswith('### '):
            s=s[4:]
            font,size,color,after='Label',13.5,teal,5
            y-=3 if ix>1 else 0
        elif cap:
            font,size,color,after='Note',10.2,gray,11
            s=s[1:-1]
        elif ref:
            font,size,color,after='Sans',10.4,ink,7
            s=re.sub(r'\[([^]]+)\]\((https?://[^)]+)\)',r'<a href="\2" color="#006E67">\1</a>',s)
        if not ref:
            s=re.sub(r'\[([^]]+)\]\((https?://[^)]+)\)',r'<a href="\2" color="#006E67">\1</a>',s)
        size*=scale
        lead=size*(1.24 if font in ('Strong','Label','Note') or ref else 1.405)
        style=ParagraphStyle('text',fontName=font,fontSize=size,leading=lead,textColor=HexColor(color),
                             spaceBefore=0,spaceAfter=0,leftIndent=15 if ref else 0,firstLineIndent=-15 if ref else 0)
        para=Paragraph(s,style)
        _,height=para.wrap(width,H)
        y-=height
        if draw:para.drawOn(pdf,L,y)
        y-=after*scale
    return y

for i,content in enumerate(pages,1):
    running(i)
    scale=1.035
    while layout(content,i,scale)<47 and scale>.86:scale-=.005
    pdf.bookmarkPage(str(i))
    pdf.addOutlineEntry(content.splitlines()[0].lstrip('# '),str(i))
    bottom=layout(content,i,scale,True)
    print(i,'body size',round(scale*10.9,1),'end',round(bottom,1))
    assert bottom>=46
    pdf.showPage()
pdf.save()

# Export the same charts for the editable Markdown source.
import subprocess,shutil
if shutil.which('pdftoppm'):
    (ROOT/'figures').mkdir(exist_ok=True)
    (ROOT/'tmp'/'pdfs').mkdir(parents=True,exist_ok=True)
    for stem,chart,h in [('accuracy',accuracy,123),('forest',forest,209),('curves',curves,200),('frozen',frozen,170)]:
        path=ROOT/'tmp'/'pdfs'/(stem+'.pdf')
        pdf=canvas.Canvas(str(path),pagesize=(width+20,h),invariant=1)
        pdf.translate(10-L,0)
        chart(h-6)
        pdf.save()
        subprocess.run(['pdftoppm','-singlefile','-r','320','-png',str(path),str(ROOT/'figures'/stem)],check=True)
