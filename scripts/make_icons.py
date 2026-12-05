import base64
from pathlib import Path
from PIL import Image,ImageDraw
import io
ROOT=Path(__file__).resolve().parents[1]/'static';ROOT.mkdir(exist_ok=True)
im=Image.new('RGBA',(64,64),(20,125,120,255));d=ImageDraw.Draw(im);d.rounded_rectangle((11,11,53,53),radius=12,outline='white',width=4);d.line((20,43,43,20),fill='white',width=5);d.polygon([(36,20),(46,17),(43,27)],fill='white');im.save(ROOT/'favicon.png')
svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect x="8" y="8" width="48" height="48" rx="12" fill="#147d78"/><path d="M18 44 46 18l-7 18-10 3-3 10z" fill="none" stroke="white" stroke-width="4" stroke-linejoin="round"/></svg>'
(ROOT/'favicon.svg').write_text(svg,encoding='utf8')
from pathlib import Path
import json
from PIL import Image
root=Path(__file__).resolve().parents[1]/'static';src=Image.open(root/'favicon.png').convert('RGBA')
for size,name in [(32,'favicon-32.png'),(180,'apple-touch-icon.png'),(192,'icon-192.png'),(512,'icon-512.png')]:src.resize((size,size),Image.Resampling.LANCZOS).save(root/name)
(root/'site.webmanifest').write_text(json.dumps({'name':'PocketPilot','short_name':'PocketPilot','theme_color':'#147d78','background_color':'#f4f3ed','display':'standalone','icons':[{'src':'/app/static/icon-192.png','sizes':'192x192','type':'image/png'},{'src':'/app/static/icon-512.png','sizes':'512x512','type':'image/png'}]},indent=2),encoding='utf8')
