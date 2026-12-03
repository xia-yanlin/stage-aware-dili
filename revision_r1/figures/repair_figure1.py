"""Render Figure 1 from the archived source data."""
import argparse
import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "revision_r1/figures/data"
ANALYSES = REPO_ROOT / "revision_r1/analyses"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--font", default="segoeui.ttf", help="Segoe UI Regular TrueType file")
args = parser.parse_args()
OUT = args.out.resolve()
OUT.mkdir(parents=True, exist_ok=True)
cache = tempfile.TemporaryDirectory(dir=OUT)
os.environ["MPLCONFIGDIR"] = cache.name
import hashlib,json,math,zlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
SRC = DATA / 'Figure1.png'
raw=Image.open(SRC)
original=Image.new('RGBA',raw.size,'white');original.alpha_composite(raw);original=original.convert('RGB')
im=original.copy(); a=np.array(original)
allowed=[]
def erase(box,color):
    allowed.append(box);im.paste(color,box)
def sample(x,y):return original.getpixel((x,y))
blue=sample(3400,740); peach=sample(3400,1770)
assert blue==(243,247,251) and peach==(255,244,239)
# Keep original, correctly antialiased label pixels at 1:1 scale, including weight differences.
labels=[original.crop(b) for b in [(3380,625,3581,720),(3380,755,3530,850),(3380,1664,3581,1758),(3380,1935,3530,2023)]]
# Two rectangles avoid the neighboring Disproportionality label outside the blue panel.
for b in [(3294,625,3581,721),(3294,721,3530,990)]:erase(b,blue)
erase((3294,1664,3581,2023),peach)
# Draw only local supersampled patches; all other canvas pixels remain unchanged.
def branches(cy,color,bg):
    box=(3294,cy-106,3374,cy+107);allowed.append(box);S=4
    patch=Image.new('RGB',((box[2]-box[0])*S,(box[3]-box[1])*S),bg);d=ImageDraw.Draw(patch)
    for endy in [cy-100,cy+100]:
        x0,y0,x1,y1=3297,cy,3363,endy
        length=math.hypot(x1-x0,y1-y0)
        for start in np.arange(0,length,18):
            end=min(start+8,length)
            pts=[((x0+(x1-x0)*v/length-box[0])*S,(y0+(y1-y0)*v/length-box[1])*S) for v in [start,end]]
            d.line(pts,fill=color,width=3*S)
            for x,y in pts:d.ellipse((x-1.5*S,y-1.5*S,x+1.5*S,y+1.5*S),fill=color)
    im.paste(patch.resize((box[2]-box[0],box[3]-box[1]),Image.Resampling.LANCZOS),box[:2])
branches(798,(22,102,168),blue)
branches(1821,(239,81,67),peach)
for label,pos in zip(labels,[(3380,650),(3380,858),(3380,1672),(3380,1882)]):
    box=(*pos,pos[0]+label.width,pos[1]+label.height);allowed.append(box);im.paste(label,pos)
# Legend: translate original circles and No concern verbatim by -180 px.
shift=180
for y in [1795,1885,1975]:
    circle=original.crop((1685,y,1755,y+68));erase((1685,y,2010,y+68),'white')
    pos=(1685-shift,y);im.paste(circle,pos);allowed.append((*pos,pos[0]+70,pos[1]+68))
no=original.crop((1775,1805,2000,1855));im.paste(no,(1595,1805));allowed.append((1595,1805,1820,1855))
font_path=args.font;font=ImageFont.truetype(font_path,167)
new_text_boxes=[]
for text,baseline in [('Ambiguous concern',1935),('Established concern',2025)]:
    # Anchor so visible left edge matches the shifted original No concern (x=1603).
    mask=Image.new('L',(1700,260));ImageDraw.Draw(mask).text((20,0),text,font=font,fill=255)
    ink=mask.getbbox(); mask=mask.crop(ink)
    mask=mask.resize((round(mask.width/4),round(mask.height/4)),Image.Resampling.LANCZOS)
    # Match the original baseline; descender in Ambiguous extends below it.
    ascent=font.getmetrics()[0];top=baseline+round((ink[1]-ascent)/4)
    pos=(1603,top);im.paste((23,35,48),pos,mask)
    box=(*pos,pos[0]+mask.width,pos[1]+mask.height);allowed.append(box);new_text_boxes.append((text,box))
erase((1155,2154,1437,2165),'white')
out=OUT/'Figure1.png'; im.save(out,dpi=(600,600),compress_level=9)
# Minimal PDF 1.4: raw RGB bytes compressed with Flate, no JPEG or resampling.
W,H=im.size;pw,ph=W*72/600,H*72/600
pixels=im.tobytes(); compressed=zlib.compress(pixels,9)
content=f'q\n{pw:.8f} 0 0 {ph:.8f} 0 0 cm\n/Im0 Do\nQ\n'.encode()
objects=[b'<< /Type /Catalog /Pages 2 0 R >>',b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.8f} {ph:.8f}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>'.encode(),f'<< /Type /XObject /Subtype /Image /Width {W} /Height {H} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Interpolate false /Filter /FlateDecode /Length {len(compressed)} >>\nstream\n'.encode()+compressed+b'\nendstream',f'<< /Length {len(content)} >>\nstream\n'.encode()+content+b'endstream']
pdf=bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n');offsets=[0]
for i,obj in enumerate(objects,1):offsets.append(len(pdf));pdf.extend(f'{i} 0 obj\n'.encode()+obj+b'\nendobj\n')
xref=len(pdf);pdf.extend(b'xref\n0 6\n0000000000 65535 f \n')
for offset in offsets[1:]:pdf.extend(f'{offset:010d} 00000 n \n'.encode())
pdf.extend(f'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode());(OUT/'Figure1.pdf').write_bytes(pdf)
# Mechanical acceptance checks.
arr=np.array(im);changed=np.any(arr!=a,axis=2);mask=np.zeros(changed.shape,bool)
for x0,y0,x1,y1 in allowed:mask[y0:y1,x0:x1]=True
assert not np.any(changed&~mask)
assert all(im.getpixel(p)==(255,255,255) for p in [(0,0),(W-1,0),(0,H-1),(W-1,H-1)])
assert np.array_equal(a[np.all(a==255,axis=2)&~mask],arr[np.all(a==255,axis=2)&~mask])
assert zlib.decompress(compressed)==Image.open(out).tobytes()
