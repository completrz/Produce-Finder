import json,io,os,sys,re,urllib.request as u,concurrent.futures as cf
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
sys.path.insert(0,'t2'); from sheet import sheet
have={r[0] for r in json.load(open('pdgot.json'))}
f=lambda r:'pd/'+r['url'].split('/')[-1].split('.')[0]+'.jpg'
T=[(r,k) for r,k in json.load(open('pd.json')) if 'Sweet-Potato' in k and f(r) not in have and not re.search(r'fly|soup|plate of|fries|flower|cooked|salad|leaf of',r['caption'],re.I) and r['width']*r['height']<6e7]
T.sort(key=lambda x:not re.search('purple|pink|red|magenta',x[0]['caption'],re.I)); print(len(T))
def g(a):
    r,k=a; o=f(r)
    try:
        if not os.path.exists(o):
            im=Image.open(io.BytesIO(u.urlopen(r['url'],timeout=30).read())); im.draft('RGB',(640,640)); im=im.convert('RGB'); im.thumbnail((480,480)); im.save(o,quality=88)
        return [o,k,r['caption'],r['license']]
    except Exception: return None
with cf.ThreadPoolExecutor(16) as e: X=[x for x in e.map(g,T[:170]) if x]
json.dump(X,open('t2/more.json','w')); print(len(X)); sheet([x[0] for x in X],'t2/more.png',17,108)
