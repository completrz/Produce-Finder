import json,io,collections,urllib.request as u,concurrent.futures as cf,zlib,os
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
o=[(r,k) for r,k in json.load(open('pd2.json')) if r['source']!='iNaturalist' and len(k)<=2]; o.sort(key=lambda x:(len(x[1]),zlib.crc32(x[0]['url'].encode()))); n=collections.Counter(); T=[]
for r,k in o:
    if min(n[x] for x in k)<45 and r['width']*r['height']<4e7: T.append((r,k)); n.update(k)
def g(a):
    r,k=a; f='pd/'+r['url'].split('/')[-1].split('.')[0]+'.jpg'
    try:
        if not os.path.exists(f):
            b=u.urlopen(r['url'],timeout=40).read(); im=Image.open(io.BytesIO(b)); im.draft('RGB',(640,640)); im=im.convert('RGB'); s=320/min(im.size); im=im.resize((max(1,round(im.width*s)),max(1,round(im.height*s))),Image.BILINEAR) if s<1 else im; im.save(f,quality=88)
        return f,k,r['caption'],r['license']
    except Exception as e: return None
if __name__=='__main__':
    print(len(T),flush=True)
    with cf.ProcessPoolExecutor(12) as e: R=[x for x in e.map(g,T,chunksize=8) if x]
    json.dump(R,open('pdgot2.json','w')); print('done',len(R),dict(collections.Counter(k for x in R for k in x[1])))
