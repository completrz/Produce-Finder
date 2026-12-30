# score everyday photos of items the cleaner sets don't cover: raw whole produce vs dish / plant / drawing
import sys,json,os,torch,collections
sys.argv=['x','0']; sys.path[:0]=['.','w']; os.chdir('./w'); sys.path.insert(0,os.getcwd())
import newmap; from head import *
have=collections.Counter(x for a in newmap.rows() if len(a[2])==1 for x in a[2])
os.chdir('..'); import sg
R=[]; n=collections.Counter()
for i,(sp,t) in oi.items():
    p=f'oi/img/{i}.jpg'; s=oiset(t)
    if not os.path.exists(p) or len(t)>2: continue
    r=[k for k in s if have[k]<100]
    if r and len(s)<=4 and min(n[k] for k in r)<90: R.append((i,r)); [n.update([k]) for k in r]
nm={k:v[0].lower() for k,v in ITEMS.items()}; ks=sorted({k for _,r in R for k in r}); print(len(R),'photos',len(ks),'items',flush=True)
G=['a photo of fresh raw whole {} at a grocery store','a photo of a raw {} on a table']; Bd=['a cooked dish on a plate','a salad in a bowl','a plant growing in a garden','a tree with leaves','flowers','a drawing or illustration','a logo or text','a person','a jar or package of food','chopped food in a pan']
T=sg.text([g.format(nm[k]) for k in ks for g in G]+Bd); E=sg.emb([f'oi/img/{i}.jpg' for i,_ in R],1).float(); S=E@T.T
g=S[:,:2*len(ks)].reshape(len(R),len(ks),2).mean(2); b=S[:,2*len(ks):].max(1).values
torch.save(dict(R=R,ks=ks,g=g,b=b),'sgrare.pt'); print('done')
