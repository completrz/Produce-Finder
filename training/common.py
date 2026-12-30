import csv,os,numpy as np,torch
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
D=os.environ.get('GROCERY_DATASET','GroceryStoreDataset/dataset').rstrip('/')+'/'
names={int(r['Class ID (int)']):r['Class Name (str)'] for r in csv.DictReader(open(D+'classes.csv'))}
prod=[i for i in names if i<28 or i>=59]
merge={74:73}                       # two potato types share one class
keep=[i for i in prod if i not in merge]
idx={c:k for k,c in enumerate(keep)}
for a,b in merge.items(): idx[a]=idx[b]
NOT=len(keep)                       # "not produce" (cartons etc.)
labels=[names[c] for c in keep]+['Not-Produce']; labels[idx[73]]='Potato'
def items(split):
    out=[]
    for l in open(D+split+'.txt'):
        p,c,_=[x.strip() for x in l.split(',')]; c=int(c)
        out.append((p,idx.get(c,NOT)))
    return out
def load(p):
    im=Image.open(D+p).convert('RGB'); w,h=im.size; s=256/min(w,h)
    im=im.resize((round(w*s),round(h*s)),Image.BILINEAR); w,h=im.size
    l,t=(w-256)//2,(h-256)//2
    return np.asarray(im.crop((l,t,l+256,t+256)))
def data(split):
    it=items(split)
    with ProcessPoolExecutor(4) as ex: X=np.stack(list(ex.map(load,[p for p,_ in it],chunksize=32)))
    return torch.from_numpy(X).permute(0,3,1,2),torch.tensor([c for _,c in it]),[p for p,_ in it]
