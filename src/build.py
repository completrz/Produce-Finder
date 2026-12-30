"""Puts everything into one HTML file: python build.py META MODEL.onnx DATASET_DIR PLU.csv NODE_MODULES"""
import re,sys,json,base64,gzip,io,subprocess,pathlib
from PIL import Image
from codes import table,ITEMS
meta,model,ds,plu,nm=sys.argv[1:]; here=pathlib.Path(__file__).parent; m=json.load(open(meta)); nm=pathlib.Path(nm)
b64=lambda b:base64.b64encode(b).decode(); gz=lambda p:b64(gzip.compress(pathlib.Path(p).read_bytes(),9))
def pic(p,s,q=78):
    im=Image.open(pathlib.Path(ds)/p).convert('RGB'); w,h=im.size; k=min(w,h); im=im.crop(((w-k)//2,(h-k)//2,(w+k)//2,(h+k)//2)).resize((s,s),Image.LANCZOS)
    f=io.BytesIO(); im.save(f,'JPEG',quality=q); return 'data:image/jpeg;base64,'+b64(f.getvalue())
items=[]
for l,r in zip(m['labels'],m['refs']):
    n,g,c,*tip=ITEMS[l]; items.append(dict(name=n,group=g,codes=c,tip=tip[0] if tip else '',img=pic(r,176)))
pct=lambda v:f"{int(v*100)}%"
T=table(plu)
data=dict(items=items,plu=T,scale=m['scale'],sure=.6,tries=[pic(p,384,82) for p in m['samples']],
 facts=[[pct(m['top3']),'of test photos had the right item in the top 3'],[pct(m['top1']),'had it as the first choice'],[f"{len({t[0] for t in T}):,}",'standard codes in search']],
 limits=f"Tested on {m['n']:,} grocery store photos kept out of training. They were taken in Swedish stores, so expect different results until it is tested on this store's produce and lighting. Its weakest items were ginger, lemons, Golden Delicious apples and mangoes. The camera knows {len(items)} items and will guess the nearest one for anything else, such as cilantro, jalapenos or berries. Use search for those.")
font=lambda f,w:f"@font-face{{font-family:'{f}';font-weight:{w};src:url(data:font/woff2;base64,{b64((nm/'@fontsource'/f.lower().replace(' ','-')/'files'/(f.lower().replace(' ','-')+f'-latin-{w}-normal.woff2')).read_bytes())}) format('woff2')}}"
ort=subprocess.run([str(nm/'.bin/esbuild'),str(nm/'onnxruntime-web/dist/ort.wasm.bundle.min.mjs'),'--bundle','--format=iife','--global-name=ort','--platform=browser','--define:import.meta.url=__here','--banner:js=var __here="https://localhost/ort.mjs";','--external:module','--external:fs','--external:node:*','--external:worker_threads'],capture_output=True,text=True)
if ort.returncode: sys.exit(ort.stderr[-3000:])
h=(here/'template.html').read_text()
for k,v in dict(FONTS='\n'.join([font('Barlow',400),font('Barlow',600),font('Barlow Condensed',700)]),DATA=json.dumps(data,ensure_ascii=False).replace('<','\\u003c'),ORT=re.sub(r'(?m)^\s*// \S*node_modules/\S+$','',ort.stdout).replace('</script','<\\/script'),APP=(here/'app.js').read_text(),MODEL=gz(model),WASM=gz(nm/'onnxruntime-web/dist/ort-wasm-simd-threaded.wasm')).items():
    assert h.count(f'/*{k}*/')==1,k; h=h.replace(f'/*{k}*/',v)
o=here.parent/'produce-finder.html'; o.write_text(h); print(o,round(len(h.encode())/1e6,1),'MB')
