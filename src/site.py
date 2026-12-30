"""Makes the installable website version from produce-finder.html"""
import pathlib,hashlib,json,zipfile
from PIL import Image,ImageDraw
R=pathlib.Path(__file__).parent.parent; o=R/'docs'; o.mkdir(exist_ok=True)
h=(R/'produce-finder.html').read_text(); v=hashlib.sha256(h.encode()).hexdigest()[:10]
h=h.replace('</title>','</title>\n<link rel="manifest" href="manifest.webmanifest"><link rel="apple-touch-icon" href="icon-192.png"><meta name="theme-color" content="#cf1020">',1)
i=h.rindex('</body>'); h=h[:i]+"<script>navigator.serviceWorker?.register('sw.js').catch(()=>{})</script>\n"+h[i:]
(o/'index.html').write_text(h)
S=1024; im=Image.new('RGB',(S,S),'#cf1020'); d=ImageDraw.Draw(im)
d.ellipse((262,350,602,770),fill='#fff'); d.ellipse((422,350,762,770),fill='#fff')
d.line((512,390,560,250),fill='#fff',width=36); d.ellipse((560,215,720,300),fill='#ffc9c4')
for s in(192,512): im.resize((s,s),Image.LANCZOS).save(o/f'icon-{s}.png')
(o/'manifest.webmanifest').write_text(json.dumps(dict(name='Produce Finder',short_name='Produce',start_url='./',scope='./',display='standalone',background_color='#cf1020',theme_color='#cf1020',icons=[dict(src=f'icon-{s}.png',sizes=f'{s}x{s}',type='image/png',purpose='any maskable') for s in(192,512)])))
(o/'sw.js').write_text("""const C='produce-%s';
self.addEventListener('install',e=>{self.skipWaiting();e.waitUntil(caches.open(C).then(c=>c.addAll(['./','manifest.webmanifest','icon-192.png','icon-512.png'].map(u=>new Request(u,{cache:'reload'})))))});
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x.startsWith('produce-')&&x!==C).map(x=>caches.delete(x)))).then(()=>clients.claim())));
self.addEventListener('fetch',e=>{if(e.request.method==='GET')e.respondWith(caches.match(e.request,{ignoreSearch:true}).then(r=>r||fetch(e.request)))});
"""%v)
with zipfile.ZipFile(R/'produce-finder-site.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(o.iterdir()): z.write(f,f.name)
