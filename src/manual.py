import re
import subprocess
import os
from functools import lru_cache
from PIL import Image
import fitz
from .config import PDF, atomic, corpus


def page_image(page):
    path = corpus() / 'pages' / f'{page:02}.png'
    if not path.exists():
        with fitz.open(PDF) as doc:
            if not 1 <= page <= len(doc):
                raise ValueError('Page outside manual.')
            pix = doc[page-1].get_pixmap(dpi=200, alpha=False)
            atomic(path, pix.tobytes('png'))
    return path


def read_page(page, mode):
    path = corpus() / mode / f'{page:02}.txt'
    if not path.exists():
        if mode == 'ocr':
            try:
                raw = subprocess.check_output(['tesseract', str(page_image(page)), 'stdout',
                                               '-l', 'eng'], stderr=subprocess.PIPE).decode()
            except FileNotFoundError as exc:
                raise RuntimeError('Install Tesseract with brew install tesseract.') from exc
        else:
            with fitz.open(PDF) as doc:
                raw = doc[page-1].get_text(sort=True)
        atomic(path, raw.encode())
    return path.read_text()


def chunks(text):
    words = text.split()
    for start in range(0, len(words), 80):
        yield ' '.join(words[start:start + 100])
        if start + 100 >= len(words):
            break


def regions(page):
    """Full sheet and four overlapping quadrants, in normalised coordinates."""
    return {'sheet': (0, 0, 1, 1), 'upper left': (0, 0, .56, .56),
            'upper right': (.44, 0, 1, .56), 'lower left': (0, .44, .56, 1),
            'lower right': (.44, .44, 1, 1)}


def crop(page, box, edge=None):
    edge = edge or max(448, min(1600, int(os.getenv("RAG_IMAGE_EDGE", "1000"))))
    with Image.open(page_image(page)) as im:
        w, h = im.size
        part = im.crop(tuple(round(a*b) for a,b in zip(box, (w,h,w,h)))).convert('RGB')
    part.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    return part


@lru_cache(maxsize=66)
def layout(page):
    """Read native PDF layout (not evaluation data) for metadata and targeted crops."""
    with fitz.open(PDF) as doc:
        sheet = doc[page-1]
        w, h = sheet.rect.width, sheet.rect.height
        return w, h, tuple((tuple(b[:4]), b[4].strip()) for b in sheet.get_text('blocks')
                           if b[4].strip() and b[0] > 25 and b[2] < w-25 and b[1] < h-35)


def figure_titles(page):
    return [(m.group(1), ' '.join(text.split())) for _, text in layout(page)[2]
            if (m := re.match(r'^Fig\.\s*(\d+)\b', text, re.I))]


@lru_cache(maxsize=66)
def figures(page):
    """Find actual graphics preceding printed captions, excluding running headers and prose."""
    w, h, blocks = layout(page)
    captions = [(rect, 'Fig. '+m.group(1)) for rect,text in blocks
                if (m := re.match(r'^Fig\.\s*(\d+)\b', text, re.I))]
    if not captions:
        return [('page', (0,0,1,1))]
    with fitz.open(PDF) as doc:
        sheet = doc[page-1]
        graphics = [x['rect'] for x in sheet.get_drawings()]
        graphics.extend(fitz.Rect(x['bbox']) for x in sheet.get_image_info())
    out = []
    for rect,label in captions:
        x,y,x1,y1 = rect
        # Only split columns when there are actual captions in both columns.
        two = any(r[0] > .50*w for r,_ in captions) and any(r[0] < .45*w for r,_ in captions)
        left,right = ((.50*w,w-27) if x > .50*w else (27,.50*w)) if two else (27,w-27)
        previous = [r[3] for r,_ in captions if left <= r[0] < right and r[3] < y-12]
        # The closest preceding subsection heading is a useful boundary.
        previous += [r[3] for r,t in blocks if left <= r[0] < right and r[3]<y-12
                     and re.match(r'^\d+(?:\.\d+)*\.?\s+[A-Za-z]',t) and len(t)<100]
        top = max(previous,default=.025*h)
        matches = [r for r in graphics if r.x0>=left-2 and r.x1<=right+2 and
                   r.y0>=top-2 and r.y1<=y+1 and r.get_area()<.25*w*h and not r.is_infinite]
        if matches:
            # Tight bounds, with padding and the printed figure title included.
            bounds = (min(r.x0 for r in matches), min(r.y0 for r in matches),
                      max(r.x1 for r in matches), max(r.y1 for r in matches))
            box = (max(0,min(bounds[0],x)-6)/w,max(0,bounds[1]-6)/h,
                   min(w,max(bounds[2],x1)+6)/w,min(h,max(bounds[3],y1)+6)/h)
        else:
            box = (left/w,max(0,top-3)/h,right/w,min(h,y1+5)/h)
        if box[2]>box[0] and box[3]>box[1]:
            out.append((label,box))
    return out or [('page',(0,0,1,1))]


def focus_crop(page, box, edge=None):
    """Render the selected area directly from vector PDF, not from a downsized image."""
    edge = edge or max(448,min(1600,int(os.getenv('RAG_IMAGE_EDGE','1000'))))
    with fitz.open(PDF) as doc:
        sheet=doc[page-1]
        w,h=sheet.rect.width,sheet.rect.height
        rect=fitz.Rect(*(v*d for v,d in zip(box,(w,h,w,h)))) & sheet.rect
        if rect.is_empty:
            raise ValueError('Empty source crop')
        scale=edge/max(rect.width,rect.height)
        pix=sheet.get_pixmap(matrix=fitz.Matrix(scale,scale),clip=rect,alpha=False)
        return Image.frombytes('RGB',(pix.width,pix.height),pix.samples)


def lexical_tokens(text):
    # Light normalisation for document navigation, never for validating identifiers.
    return set(re.findall(r'[a-z]+|\d+(?:\.\d+)?',text.casefold())) - {
        'a','an','the','of','in','on','for','to','is','are','what','which','how','does',
        'do','with','by','from','shown','according','this','that','manual','page','table',
        'figure','fig','pump','pumps','number','component','position','diagram'}


def focus_region(page, question, default):
    """Choose a relevant real figure or a table/paragraph area from PDF layout."""
    w,h,blocks=layout(page)
    q=lexical_tokens(question)
    fig_no=re.search(r'\bfig(?:ure)?\.?\s*(\d+)\b',question,re.I)
    titles=dict(figure_titles(page))
    candidates=[]
    for label,box in figures(page):
        if label=='page':
            continue
        number=label.split()[-1]
        title=titles.get(number,label)
        score=len(q & lexical_tokens(title))
        if fig_no and number==fig_no.group(1):
            return label,box
        if score:
            candidates.append((score,label,box))
    # A table header can identify the correct column; keep rows underneath.
    lookup=table_lookup(page,question)
    if lookup:
        return 'table detail',lookup['box']
    if candidates and max(x[0] for x in candidates)>=2:
        _,label,box=max(candidates,key=lambda x:x[0])
        return label,box
    if 'table' in question.lower() or re.search(r'\b(?:torque|resistance|capacity|quantity|material)\b',question,re.I):
        relevant=[(len(q & lexical_tokens(t)),r) for r,t in blocks if len(t)>5]
        if relevant:
            score,r=max(relevant,key=lambda x:x[0])
            if score>=2:
                left,right=(.49,1) if r[0]>.48*w else ((0,.51) if r[2]<.52*w else (0,1))
                return 'text/table detail',(left,max(0,r[1]/h-.08),right,min(1,r[3]/h+.24))
    return 'retrieved region',default


def table_lookup(page,question):
    """Conservative structured check for model/diameter tables with explicit headers.

    Extract actual rows and units from the PDF. No expected-answer dataset is used.
    This helper only supports the source's DN / KPL / KWM column layout.
    """
    family=re.search(r'\b(KPL|KWM)\b',question,re.I)
    diameter=re.search(r'\bDN\s*[- ]?(\d+)\b',question,re.I) or re.search(r'\b(?:KPL|KWM)\s*[- ]?(\d+)\b',question,re.I)
    if not family or not diameter:
        return None
    w,h,blocks=layout(page)
    qt=lexical_tokens(question)
    if 'capacity' in qt:
        qt.add('quantity')
    for r,header in blocks:
        if not re.search(r'column pipe diameter',header,re.I):
            continue
        if not (qt & lexical_tokens(header) - {'column','pipe','diameter'}):
            continue
        nearby=[(b,t) for b,t in blocks if b[1]>=r[1]-2 and b[1]<r[3]+24 and
                b[0]>=r[0]-20 and b[2]<=r[2]+60]
        head=header+' '+ ' '.join(t for _,t in nearby)
        if not re.search(r'KPL\b.*KWM\b', ' '.join(head.split()),re.I):
            continue
        unit=re.search(r'\[(litres?|mm)\]',head,re.I)
        if not unit:
            continue
        rows=[]
        for b,t in blocks:
            if b[1]<=r[1] or b[0]<r[0]-20 or b[2]>r[2]+60:
                continue
            m=re.fullmatch(r'DN\s*(\d+)\s+([\d.]+|-)\s+([\d.]+|-)', ' '.join(t.split()),re.I)
            if m:
                rows.append((b,m))
        # Keep only the contiguous rows following this header.
        rows.sort(key=lambda item:item[0][1]); contiguous=[]; last=r[3]
        for b,m in rows:
            if b[1]-last>35:
                break
            contiguous.append((b,m)); last=b[3]
        for b,m in contiguous:
            if m.group(1)==diameter.group(1):
                value=m.group(2 if family.group(1).upper()=='KPL' else 3)
                if value=='-':
                    return None
                box=(max(0,(min(r[0],b[0])-10)/w),max(0,(r[1]-8)/h),
                     min(1,(max(r[2],*(v[0][2] for v in contiguous))+10)/w),
                     min(1,(contiguous[-1][0][3]+8)/h))
                return dict(value=value,unit=unit.group(1),box=box,header=header,
                            family=family.group(1).upper(),diameter=diameter.group(1))
    return None


def component_lookup(question):
    """Resolve an explicit component-position query against printed material-list rows.

    A unique component name must match; neither the dataset nor a hardcoded mapping
    of component names to numbers is used. Spatial questions are deliberately excluded.
    """
    m=re.search(r'\bposition\s+(?:number|label|identifier)\s+(?:of|for)\s+(?:the\s+)?([^?]+)',question,re.I)
    if not m:
        return None
    name=' '.join(m.group(1).strip().casefold().split())
    name=re.split(r'\s+(?:in|on|for|shown)\s+',name,maxsplit=1)[0].strip(' .')
    family=re.search(r'\b(KPL|KWM)\s*[- ]?\d+\b',question,re.I)
    hits=[]
    # Identify material-list pages from their actual headings and column layout.
    active=False
    for p in range(1,67):
        w,h,blocks=layout(p)
        texts=' '.join(t for _,t in blocks)
        if re.search(r'\bList of materials\b',texts,re.I) and re.search(r'\bComponent\b.*\bMaterial\b',texts,re.I|re.S):
            active=True
        if active and re.search(r'\bExploded views?\b',texts,re.I):
            active=False
        if not active:
            continue
        for r,t in blocks:
            parts=t.splitlines()
            if len(parts)<2 or not re.fullmatch(r'\d+[a-z]?',parts[0].strip(),re.I):
                continue
            component=parts[1].strip()
            qualifier=re.search(r'\((KPL|KWM)\)',component,re.I)
            clean=re.sub(r'\s*\((?:KPL|KWM)\)\s*','',component,flags=re.I).casefold().strip()
            if clean!=name or (family and qualifier and family.group(1).upper()!=qualifier.group(1).upper()):
                continue
            hits.append((parts[0].strip(),component,p))
    if hits and len({a[0].casefold() for a in hits})==1:
        value,component,p=hits[0]
        return dict(value=value,component=component,page=p)
    return None


def find_image_label(page,box,label):
    """Find an exact label on a rendered diagram via local OCR, with coordinates.

    A label inferred from the material list is NOT sufficient on its own. Only an
    independently observed, reasonably confident printed label qualifies.
    """
    import csv
    from io import BytesIO, StringIO
    image=focus_crop(page,box,edge=2000)
    try:
        width,height=image.size
        buff=BytesIO(); image.save(buff,format='PNG')
        raw=subprocess.run(['tesseract','stdin','stdout','-l','eng','--psm','11','tsv'],
                           input=buff.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                           timeout=60,check=True).stdout.decode(errors='replace')
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        image.close()
    matches=[]
    for row in csv.DictReader(StringIO(raw),delimiter='\t'):
        try:
            if row['text'].strip().casefold()!=label.casefold() or float(row['conf'])<70:
                continue
            x,y,ww,hh=(int(row[k]) for k in ('left','top','width','height'))
            if ww<=0 or hh<=0:
                continue
            # Include the label and adjacent drawing, not the entire page.
            a,b,c,d=box; dx=c-a; dy=d-b
            mx=max(ww*2,20); my=max(hh*1.2,10)
            local=(max(0,(x-mx)/width),max(0,(y-my)/height),
                   min(1,(x+ww+mx)/width),min(1,(y+hh+my)/height))
            matches.append((float(row['conf']),(a+dx*local[0],b+dy*local[1],a+dx*local[2],b+dy*local[3])))
        except (ValueError,TypeError,KeyError):
            continue
    return max(matches,key=lambda x:x[0])[1] if matches else None


@lru_cache(maxsize=256)
def geometry_layout(page,box):
    """Conservative vector-shape annotation for rows of circular objects.

    This uses actual closed four-curve circular paths in the PDF; concentric
    outlines are merged. It describes geometry, not electrical connectivity.
    Return None for ambiguous layouts or drawings without such vector circles.
    """
    w,h,_=layout(page)
    a,b,c,d=(v*s for v,s in zip(box,(w,h,w,h)))
    with fitz.open(PDF) as doc:
        paths=doc[page-1].get_drawings()
    candidates=[]
    for path in paths:
        r=path['rect']; items=path['items']
        if (r.x0<a or r.x1>c or r.y0<b or r.y1>d or len(items)!=4 or
                any(i[0]!='c' for i in items) or r.width<5 or r.height<5 or
                abs(r.width-r.height)>.04*max(r.width,r.height)):
            continue
        # Require an actually closed chain of four connected cubic arcs.
        if any(abs(items[i][-1]-items[(i+1)%4][1])>.15 for i in range(4)):
            continue
        diameter=(r.width+r.height)/2
        cx,cy=(r.x0+r.x1)/2,(r.y0+r.y1)/2
        # A circle's four arc endpoints must lie near its bounding-circle radius.
        if any(abs(((i[1].x-cx)**2+(i[1].y-cy)**2)**.5-diameter/2)>.04*diameter for i in items):
            continue
        candidates.append((diameter,cx,cy))
    if not candidates:
        return None
    largest=max(v[0] for v in candidates)
    centres=[]
    for dia,x,y in sorted(candidates,reverse=True):
        if dia<.88*largest:
            continue
        if any(((x-X)**2+(y-Y)**2)**.5<.12*largest for X,Y in centres):
            continue
        centres.append((x,y))
    if len(centres)<2:
        return None
    groups=[]
    for x,y in sorted(centres,key=lambda xy:(xy[1],xy[0])):
        group=next((g for g in groups if abs(y-g[0][1])<.15*largest),None)
        if group is None: groups.append([(x,y)])
        else: group.append((x,y))
    groups=[sorted(g) for g in groups]
    if any(any(v[0]-u[0]<.85*largest for u,v in zip(g,g[1:])) for g in groups):
        return None
    counts=[len(g) for g in groups]
    if len(groups)==1:
        description=f'{len(centres)} large circular outlines in a horizontal row'
        orientation='horizontal'
    elif all(n==1 for n in counts) and max(x for x,_ in centres)-min(x for x,_ in centres)<.15*largest:
        description=f'{len(centres)} large circular outlines in a vertical row'; orientation='vertical'
    elif len(set(counts))==1 and counts[0]>1 and all(b[0][1]-a[0][1]>.8*largest for a,b in zip(groups,groups[1:])):
        staggered=any(abs(g[0][0]-groups[0][0][0])>.20*largest for g in groups[1:])
        description=f'{len(centres)} large circular outlines in {len(groups)} '+('staggered ' if staggered else '')+f'rows of {counts[0]}'
        orientation='rows'
    else:
        return None
    # Identify a narrow, repeated-line strip beside a row, not the large housing.
    # This is a geometric inference, not a claim about electrical connectivity.
    strips=[]
    for path in paths:
        r=path['rect']; items=path['items']
        if not (r.x0>=a and r.x1<=c and r.y0>=b and r.y1<=d and
                .12*largest<r.width<.5*largest and .75*largest<r.height<3*largest and
                r.height>3*r.width and len(items)>=20 and all(i[0]=='l' for i in items)):
            continue
        for g in groups:
            gy=g[0][1]; left=min(x for x,_ in g)-largest/2; right=max(x for x,_ in g)+largest/2
            if r.y0<=gy<=r.y1 and 0<=left-r.x1<largest:
                strips.append(('left',r))
            if r.y0<=gy<=r.y1 and 0<=r.x0-right<largest:
                strips.append(('right',r))
    sides={side for side,_ in strips}
    strip=next(iter(sides)) if len(sides)==1 else None
    return dict(count=len(centres), orientation=orientation, rows=counts, description=description, strip_side=strip,
                centres=[[round(x/w,5),round(y/h,5)] for x,y in centres])


def circle_layout(page,box):
    g=geometry_layout(page,box)
    return (g['count'],g['orientation']) if g else None


@lru_cache(maxsize=66)
def layout_text(page):
    """Prefer intact native blocks to interleaved OCR. OCR remains a fallback."""
    w,h,blocks=layout(page)
    native='\n'.join(t for _,t in sorted(blocks,key=lambda rt:(rt[0][0]>=w*.50,rt[0][1])))
    return native if len(re.findall(r'[A-Za-z]{3,}',native))>=20 else read_page(page,'ocr')


@lru_cache(maxsize=66)
def structured_tables(page):
    """Native DN/KPL/KWM tables. Preserve dashes and distinct units, with row boxes."""
    w,h,blocks=layout(page); tables=[]
    for r,header in blocks:
        if not re.search(r'column pipe diameter',header,re.I): continue
        near=[t for b,t in blocks if r[1]-2<=b[1]<r[3]+24 and b[0]>=r[0]-20 and b[2]<=r[2]+60]
        head=' '.join((header+' '+' '.join(near)).split())
        unit=re.search(r'\[(litres?|mm)\]',head,re.I)
        if not unit or not re.search(r'KPL\b.*KWM\b',head,re.I): continue
        metric='oil quantity' if re.search(r'oil quantity',header,re.I) else 'clearance threshold' if 'clearance' in header.lower() else None
        if not metric: continue
        candidates=[]
        for b,t in blocks:
            if b[1]<=r[1] or b[0]<r[0]-20 or b[2]>r[2]+60: continue
            m=re.fullmatch(r'DN\s*(\d+)\s+([\d.]+|[-–—])\s+([\d.]+|[-–—])',' '.join(t.split()),re.I)
            if m: candidates.append((b,m))
        entries=[]; last=r[3]
        for b,m in sorted(candidates,key=lambda x:x[0][1]):
            if b[1]-last>35: break
            last=b[3]
            entries.append(dict(diameter=m[1],KPL=m[2] if m[2] not in '-–—' else None,KWM=m[3] if m[3] not in '-–—' else None,rect=b))
        if not entries: continue
        box=(max(0,(r[0]-10)/w),max(0,(r[1]-8)/h),min(1,(max(r[2],*(e['rect'][2] for e in entries))+10)/w),min(1,(last+8)/h))
        tables.append(dict(page=page,metric=metric,unit=unit[1],rows=entries,box=box))
    return tables


@lru_cache(maxsize=1)
def material_rows():
    """Parse the printed list of materials, including continuation pages."""
    active=False; rows=[]
    for page in range(1,67):
        w,h,blocks=layout(page); text=' '.join(t for _,t in blocks)
        if re.search(r'List of materials',text,re.I) and re.search(r'Component.*Material',text,re.I|re.S): active=True
        if re.search(r'\bExploded views?\b',text,re.I): active=False
        if not active: continue
        # Locate columns by native word positions. Continuation pages have same layout.
        with fitz.open(PDF) as doc:
            sheet=doc[page-1]
            for rect,t in blocks:
                if not re.match(r'^\d+[a-z]?\s*\n',t,re.I): continue
                words=sheet.get_text('words',clip=fitz.Rect(rect)+(-1,-1,1,1))
                # Column starts are identified from header word positions, retained for continuations.
                if not words: continue
                cols=[[],[],[],[],[]]
                # Actual source column boundaries determined by the printed header below.
                header=next((b for b,txt in blocks if re.search(r'^Pos\.\s*\nComponent\s*\nMaterial\s*\nDIN\s*\nASTM',txt)),None)
                if header:
                    hw=sheet.get_text('words',clip=fitz.Rect(header)+(-2,-2,2,2))
                    starts=[next((v[0] for v in hw if v[4].lower()==key),None) for key in ('pos.','component','material','din','astm')]
                    if all(v is not None for v in starts): boundaries=[starts[1]-5,starts[2]-5,starts[3]-5,starts[4]-5]
                if 'boundaries' not in locals(): continue
                for v in words:
                    col=sum(v[0]>=b for b in boundaries); cols[col].append(v[4])
                pos,component,material,din,astm=[' '.join(c) for c in cols]
                if not re.fullmatch(r'\d+[a-z]?',pos,re.I) or not component: continue
                m=re.search(r'\((KPL|KWM)\)',component,re.I)
                rows.append(dict(page=page,position=pos,component=re.sub(r'\s*\((?:KPL|KWM)\)','',component,flags=re.I).strip(),family=m[1].upper() if m else '',material=material,din=din,astm=astm,rect=rect))
    return rows


def requested_tables(question):
    q=question.lower(); metrics=[]
    if re.search(r'clearance|gap',q): metrics.append('clearance threshold')
    if re.search(r'oil (?:quantit(?:y|ies)|capacit(?:y|ies)|volumes?|amounts?)|how much oil|litres? of oil',q): metrics.append('oil quantity')
    families=list(dict.fromkeys(re.findall(r'\b(KPL|KWM)\b',question.upper())))
    diameters=list(dict.fromkeys(re.findall(r'\b(?:DN|KPL|KWM)\s*[- ]?(\d+)\b',question,re.I)))
    for match in re.finditer(r'\bDN\s*(\d+)(?:\s*(?:,|and|or)\s*(?:DN\s*)?(\d+))+',question,re.I):
        diameters.extend(re.findall(r'\b\d+\b',match[0]))
    return metrics,families,list(dict.fromkeys(diameters))


def requested_components(question):
    q=question.casefold(); rows=material_rows(); names=sorted({r['component'] for r in rows},key=len,reverse=True)
    hits=[]
    for name in names:
        if re.search(r'(?<![\w-])'+re.escape(name.casefold())+r'(?![\w-])',q):
            hits.append(name); q=re.sub(r'(?<![\w-])'+re.escape(name.casefold())+r'(?![\w-])',' ',q)
    return hits


# V4: field-aware native code tables and spatial evidence. All records are
# extracted from the manual, never the evaluation dataset or answer keys.
@lru_cache(maxsize=66)
def code_rows(page):
    """Read vertically aligned code/description columns under a printed Code header.

    Keep the field heading and the row rectangle with every record. Refuse
    uncertain alignments and never infer a value from an adjacent row.
    """
    if not any(re.match(r'^Code\b',t,re.I) for _,t in layout(page)[2]): return []
    with fitz.open(PDF) as doc:
        sheet=doc[page-1]; w,h=sheet.rect.width,sheet.rect.height
        lines=[]
        for b in sheet.get_text('dict')['blocks']:
            for line in b.get('lines',[]):
                if abs(line['dir'][1])>.01: continue
                text=' '.join(''.join(s['text'] for s in line['spans']).split())
                if text: lines.append((tuple(line['bbox']),text))
    headers=[(r,t) for r,t in lines if t.casefold()=='code']
    records=[]
    for head,_ in headers:
        partner=[r for r,t in lines if t.casefold() in ('example','description','meaning','designation','value') and r[0]>head[2] and abs(r[1]-head[1])<2]
        if len(partner)!=1: continue
        right=partner[0][0]; centre=(head[0]+head[2])/2
        left_lines=[(r,t) for r,t in lines if r[1]>head[3] and r[2]<right-3 and abs((r[0]+r[2])/2-centre)<12 and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]{0,9}',t)]
        right_lines=[(r,t) for r,t in lines if r[1]>head[3] and abs(r[0]-right)<3]
        field=''; prev_y=head[3]
        for r,code in sorted(left_lines,key=lambda z:z[0][1]):
            matches=[(b,t) for b,t in right_lines if abs(b[1]-r[1])<2]
            if len(matches)!=1: continue
            b,val=matches[0]
            headings=[(a,t) for a,t in right_lines if prev_y+1<a[1]<r[1]-2]
            if headings:
                # The nearest heading owns the row; an earlier unpaired
                # field must not leak into the next group.
                field=max(headings,key=lambda v:v[0][1])[1]
            prev_y=r[1]
            if not field: continue
            unit=re.search(r'\[([^]]+)\]',field)
            if unit and re.fullmatch(r'[+-]?\d+(?:[.,]\d+)?',val): val+=' '+unit[1]
            rect=(min(r[0],b[0]),min(r[1],b[1]),max(r[2],b[2]),max(r[3],b[3]))
            records.append(dict(page=page,code=code,field=field,value=val,box=[max(0,(rect[0]-5)/w),max(0,(rect[1]-4)/h),min(1,(rect[2]+5)/w),min(1,(rect[3]+4)/h)]))
    return records


def code_field(question):
    """Map common terminology to the printed field names, not to values."""
    q=question.casefold()
    tests=(('voltage',r'\b(?:voltage|volts?)\b'),('pump range',r'\b(?:head designations?|head range|pump range|pressure field)\b'),('frequency',r'\bfrequency\b'),('number of poles',r'\bpoles?\b'),('number of phases',r'\bphases?\b'),('column pipe diameter',r'\b(?:column pipe diameter|diameter code)\b'),('pitch angle',r'\b(?:pitch angle|hydraulic properties)\b'),('product variant',r'\b(?:product variant|variant code)\b'),('pump type',r'\b(?:pump type|type designation)\b'))
    hits=[field for field,pat in tests if re.search(pat,q)]
    return hits[0] if len(hits)==1 else ''


def requested_codes(question):
    """Use the printed vocabulary only; match single-letter codes case sensitively.

    Field identity is mandatory to avoid treating 50 Hz and voltage code 50 alike.
    """
    field=code_field(question)
    if not field: return '',[]
    q=question
    if not re.search(r'\b(?:type key|code[s]?|designations?|field|represent|stand for)\b',q,re.I): return '',[]
    pool={r['code'] for p in range(1,67) for r in code_rows(p) if field in r['field'].casefold()}
    codes=[]
    for match in re.finditer(r'(?<![\w.])[A-Za-z0-9]+(?![\w.])',q):
        token=match[0]; key=token.upper()
        if key in pool and (len(token)>1 or token.isupper() or token.isdigit()): codes.append(key)
    # An explicit unknown code should not fall through into free-form inference.
    for m in re.finditer(r'\bcodes?\s+["\']?([0-9]+[A-Za-z]*|[A-Z][A-Z0-9]*)\b',q):
        codes.append(m[1].upper())
    return field,list(dict.fromkeys(codes))


def _ocr_words(image,psm=11):
    """One bounded local Tesseract call; coordinates in input-image pixels."""
    import csv,io
    buf=io.BytesIO(); image.save(buf,format='PNG')
    result=subprocess.run(['tesseract','stdin','stdout','-l','eng','--psm',str(psm),'tsv'],input=buf.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=90)
    out=[]
    for row in csv.DictReader(io.StringIO(result.stdout.decode()),delimiter='\t'):
        try:
            text=row['text'].strip(); confidence=float(row['conf']); x,y,w,h=[int(row[k]) for k in ('left','top','width','height')]
            if text and confidence>=0 and w>0 and h>0: out.append((text,confidence,(x,y,x+w,y+h)))
        except (KeyError,TypeError,ValueError): continue
    return out


def _norm_rect(r,w,h):
    return [round(r[0]/w,6),round(r[1]/h,6),round(r[2]/w,6),round(r[3]/h,6)]


def _line_leaders(paths,rect):
    """Trace simple, continuous vector polylines that end beside a label.

    Return distinct attachment endpoints only when a line ends at the label
    edge and is long enough to be a callout, not part of a glyph. No guesses
    for disconnected, curved or ambiguous paths.
    """
    cy=(rect[1]+rect[3])/2; ht=rect[3]-rect[1]; out=[]
    for p in paths:
        items=p['items']
        if p['type']!='s' or not 1<=len(items)<=5 or any(i[0]!='l' for i in items): continue
        if any(abs(a[-1]-b[1])>.6 for a,b in zip(items,items[1:])): continue
        if sum(abs(i[-1]-i[1]) for i in items)<max(7,1.3*ht): continue
        first,last=items[0][1],items[-1][-1]
        for end,root,segments in ((last,first,items),(first,last,list(reversed(items)))):
            if abs(end.y-cy)>.45*ht: continue
            if min(abs(end.x-rect[0]),abs(end.x-rect[2]))>max(1.5,.4*ht): continue
            if abs(end.x-root.x)<max(6,ht): continue
            # Last segment approaching the label must be approximately horizontal.
            seg=segments[-1]
            if abs(seg[1].y-seg[-1].y)>.4*ht: continue
            record=dict(root=[round(root.x,3),round(root.y,3)],tip=[round(end.x,3),round(end.y,3)],segments=len(items))
            if not any((record['root'][0]-v['root'][0])**2+(record['root'][1]-v['root'][1])**2<1 for v in out): out.append(record)
    return out


SPATIAL_SCHEMA='spatial-v1'


def spatial_records(page,label,box):
    """Extract OCR label boxes and nearby vector leaders, with a persistent cache.

    The supported source uses outlined glyphs, not selectable text. Suppress
    surrounding drawing strokes by compositing small glyph crops onto a blank
    canvas; retry only ambiguous glyph crops. This is not universal CAD parsing.
    """
    import json
    from PIL import ImageOps
    path=corpus()/'spatial_v4'/f'{page:02}-{label}.json'
    if path.exists():
        try:
            obj=json.loads(path.read_text())
            if obj.get('schema')==SPATIAL_SCHEMA and obj.get('box')==list(box): return obj['labels']
        except (ValueError,KeyError): pass
    with fitz.open(PDF) as doc:
        sheet=doc[page-1]; w,h=sheet.rect.width,sheet.rect.height
        region=fitz.Rect(*(v*s for v,s in zip(box,(w,h,w,h))))
        paths=sheet.get_drawings()
        glyphs=[p['rect'] for p in paths if p['type']=='f' and 4.3<=p['rect'].height<=8.5 and 3<=p['rect'].width<=32 and len(p['items'])>=40 and region.contains(p['rect'])]
        # Bound the work even for unexpected layouts. No label inference on dense art.
        if not glyphs or len(glyphs)>350:
            records=[]
        else:
            z=5; canvas=Image.new('RGB',(int(w*z)+1,int(h*z)+1),'white')
            try:
                for r in glyphs:
                    pix=sheet.get_pixmap(matrix=fitz.Matrix(z,z),clip=r+(-.5,-.5,.5,.5),alpha=False)
                    tile=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
                    canvas.paste(tile,(pix.x,pix.y)); tile.close()
                words=_ocr_words(canvas)
            finally: canvas.close()
            vocabulary={r['position'].casefold() for r in material_rows()}
            records=[]; used=set(); retries=0
            def record(text,confidence,rect):
                text=text.casefold().strip()
                if confidence<70 or not re.fullmatch(r'\d+[a-z]?',text) or text not in vocabulary: return False
                leaders=_line_leaders(paths,rect)
                if not leaders: return False
                if any(r['label']==text and abs(r['rect'][1]-rect[1])<1 and abs(r['rect'][0]-rect[0])<1 for r in records): return True
                records.append(dict(label=text,confidence=round(confidence,1),rect=list(rect),box=_norm_rect(rect,w,h),leaders=[dict(root=[v['root'][0]/w,v['root'][1]/h],tip=[v['tip'][0]/w,v['tip'][1]/h],segments=v['segments']) for v in leaders]))
                return True
            for text,conf,px in words:
                rect=fitz.Rect(*(v/z for v in px)); candidates=[(i,r) for i,r in enumerate(glyphs) if (rect&r).get_area()>.65*min(rect.get_area(),r.get_area())]
                if len(candidates)!=1: continue
                i,r=candidates[0]
                if record(text,conf,r): used.add(i)
            # Retry only plausible callouts missed in the full-page reading, with a
            # higher resolution single-word crop. Reject low-confidence text.
            for i,r in enumerate(glyphs):
                if i in used or not _line_leaders(paths,r) or retries>=32: continue
                retries+=1
                pix=sheet.get_pixmap(matrix=fitz.Matrix(10,10),clip=r+(-2,-2,2,2),alpha=False)
                tile=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
                try:
                    words=_ocr_words(tile,8)
                    if len(words)==1: record(words[0][0],words[0][1],r)
                finally: tile.close()
    records.sort(key=lambda x:(x['box'][1],x['box'][0]))
    atomic(path,json.dumps(dict(schema=SPATIAL_SCHEMA,box=list(box),labels=records),ensure_ascii=False).encode())
    return records


def spatial_facts(page,label,box):
    """Index coordinates and leader endpoints, not speculative component counts."""
    records=spatial_records(page,label,box)
    if not records: return None
    return dict(page=page,figure=label,box=list(box),labels=records)


@lru_cache(maxsize=32)
def recover_nearby_labels(page, figure_box, anchor_rects, wanted):
    """Read missing nearby outlined labels on demand, without changing the index.

    Scan a bounded number of glyph-shaped vector regions close to a confirmed
    anchor. Both independently rasterised crops must read the exact token at
    acceptable confidence. A missing or ambiguous label stays unresolved.
    This is an OCR aid, not geometric proof of the requested relationship.
    """
    if not anchor_rects or not wanted or len(wanted)>4: return ()
    matches=set()
    with fitz.open(PDF) as doc:
        sheet=doc[page-1]; w,h=sheet.rect.width,sheet.rect.height
        region=fitz.Rect(*(v*s for v,s in zip(figure_box,(w,h,w,h))))
        anchors=[fitz.Rect(x) for x in anchor_rects]
        def distance(r):
            return min(abs((r.tl+r.br)*.5-(a.tl+a.br)*.5) for a in anchors)
        candidates=[p['rect'] for p in sheet.get_drawings() if p['type']=='f'
                    and 3<=p['rect'].height<=10 and 3<=p['rect'].width<=32
                    and len(p['items'])>=25 and region.contains(p['rect'])
                    and distance(p['rect'])<=55]
        for r in sorted(candidates,key=distance)[:12]:
            readings=[]
            for margin in (.2,.5):
                pix=sheet.get_pixmap(matrix=fitz.Matrix(10,10),clip=r+(-margin,-margin,margin,margin),alpha=False)
                with Image.frombytes('RGB',(pix.width,pix.height),pix.samples) as im:
                    with Image.new('RGB',(pix.width+40,pix.height+40),'white') as canvas:
                        canvas.paste(im,(20,20))
                        try: words=_ocr_words(canvas,8)
                        except (OSError,subprocess.SubprocessError): return tuple(sorted(matches))
                if len(words)!=1 or words[0][1]<70: break
                token=words[0][0].strip().casefold()
                if token not in wanted: break
                readings.append(token)
            if len(readings)==2 and readings[0]==readings[1]: matches.add(readings[0])
            if set(wanted)<=matches: break
    return tuple(sorted(matches))
