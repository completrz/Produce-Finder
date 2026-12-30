import sys,json,re,zlib,numpy as np,torch,os
sys.path.insert(0,'../src'); from items import ITEMS
from timm.data import ImageNetInfo
K=list(ITEMS)+['Not-Produce']; X={k:i for i,k in enumerate(K)}; NP=X['Not-Produce']
A={'Apple':'Golden-Delicious Granny-Smith Pink-Lady Red-Delicious Royal-Gala McIntosh','Granny Smith':'Granny-Smith','Pear':'Green-Pear Kaiser Asian-Pear','Asian pear':'Asian-Pear','Honeydew':'Honeydew-Melon','Opo squash':'Opo','Sweet potato':'Sweet-Potato',
'Bell pepper':'Green-Bell-Pepper Orange-Bell-Pepper Red-Bell-Pepper Yellow-Bell-Pepper','Butternut squash':'Butternut','Acorn squash':'Acorn','Yellow squash':'Yellow-Squash','Mandarin':'Satsumas','Grapefruit':'Red-Grapefruit','Eggplant':'Aubergine','Star fruit':'Star-Fruit','Passion fruit':'Passion-Fruit','Dragon fruit':'Dragon-Fruit',
'Green bean':'Green-Bean','Snow pea':'Snow-Pea','Brussels sprout':'Brussels','Red cabbage':'Red-Cabbage','Napa cabbage':'Napa','Bok choy':'Bok-Choy','Lettuce':'Lettuce Romaine Red-Leaf','Red leaf':'Red-Leaf','Carrot':'Carrots','Beet':'Red-Beet','Russet':'Potato','Yukon':'Potato','Fingerling':'Potato','Onion':'Yellow-Onion Red-Onion Shallot Pearl-Onion','Red onion':'Red-Onion','Pearl onion':'Pearl-Onion','Green onion':'Green-Onion','Elephant garlic':'Garlic',
'Tomato':'Beef-Tomato Regular-Tomato Vine-Tomato Roma Cherry-Tomato','Roma tomato':'Roma','Cherry tomato':'Cherry-Tomato','Mushroom':'Mushroom Brown-Cap-Mushroom','Oyster mushroom':'Oyster-Mushroom','Prickly pear':'Prickly-Pear','Bitter melon':'Bitter-Melon'}
def oiset(t):
    s=set()
    for x in sorted(t):
        g=set(A.get(x,x).split()) if x in A else {x}
        if g-set(X): raise SystemExit(f'unmapped {x} {g}')
        s|=g
    # a specific label beats the broad one that contains it
    for x in t:
        g=set(A.get(x,x).split()) if x in A else {x}
        if len(g)>1 and any((set(A.get(y,y).split()) if y in A else {y})<g for y in t if y!=x): s-=g-set().union(*[(set(A.get(y,y).split()) if y in A else {y}) for y in t if y!=x])
    return s
def gset(p):
    c=p.split('/')[-1].rsplit('_',1)[0]; c={'Anjou':'Green-Pear','Conference':'Kaiser','Floury-Potato':'Potato','Solid-Potato':'Potato'}.get(c,c)
    if '/Packages/' in p: return {'Not-Produce'}
    return {c}
oi=json.load(open('../oi/oi.json')); from want21 import SYN
info=ImageNetInfo('imagenet21k_goog'); H=np.load('head21k.npz')
def load(v):
    d=np.load(f'feat{v}.npz'); return list(d['k']),torch.from_numpy(d['f'].astype(np.float32))
def meta(k):
    if k.startswith('oi/'): i=k[3:]; s=oiset(oi[i][1]); return s,('te' if zlib.crc32(i.encode())%5==0 else 'tr'),'oi',len(oi[i][1])
    p=k[2:]; return gset(p),('te' if p.startswith('test') else 'tr'),'g',1
def mask(S):
    m=torch.zeros(len(S),len(K),dtype=torch.bool)
    for r,s in enumerate(S): m[r,[X[x] for x in s]]=True
    return m
if __name__=='__main__':
    views=[int(v) for v in sys.argv[1].split(',')]; F=[];S=[];T=None;KEY=[]
    for v in views:
        k,f=load(v); M=[meta(x) for x in k]; tr=[i for i,m in enumerate(M) if m[1]=='tr']; F.append(f[tr]); S+=[M[i][0] for i in tr]; KEY+=[k[i] for i in tr]
        te=[i for i,m in enumerate(M) if m[1]=='te']
        if v==0: T=(f[te],[M[i] for i in te],[k[i] for i in te])
        if v==1: T1=f[te]
    F=torch.cat(F); Mk=mask(S); cnt=(Mk.float()/Mk.sum(1,keepdim=True)).sum(0); data=cnt>=4*len(views); print('no-data items:',[K[i] for i in range(len(K)) if not data[i]])
    mu,sd=F.mean(0),F.std(0)+1e-3; W0=torch.zeros(len(K),F.shape[1])
    hw=torch.from_numpy(H['w']); hw=hw-hw.mean(0)
    for a,i in X.items():
        if a in SYN: W0[i]=hw[SYN[a]].mean(0)
    Z=lambda f:(f-mu)/sd
    W0=W0*sd; W0=W0*(6/ (Z(F[::7])@W0.T).std(0).clamp(min=1e-3)[:,None]).clamp(max=50)*0.5
    w=(Mk.float()/cnt.clamp(min=20)**.5).sum(1)/Mk.sum(1); w=w/w.mean(); best=None
    va=torch.tensor([zlib.crc32(q.encode())%10==0 for q in KEY])
    def fit(wd,ep,sub):
        torch.manual_seed(0); D=torch.zeros_like(W0,requires_grad=True); b=torch.zeros(len(K),requires_grad=True); o=torch.optim.AdamW([D,b],2e-3,weight_decay=wd); ix=torch.where(sub)[0]; n=0; N=ep*(len(ix)//256); sc=torch.optim.lr_scheduler.OneCycleLR(o,4e-3,total_steps=N+1)
        for e in range(ep):
            for j in ix[torch.randperm(len(ix))][:len(ix)//256*256].split(256):
                z=torch.nn.functional.dropout(Z(F[j]),.4)@(W0+D).T+b; z=z.masked_fill(~data,-1e4); lp=z.log_softmax(1)
                p=torch.logsumexp(lp.masked_fill(~Mk[j],-1e4),1); l=(-(.93*p+.07*lp[:,data].mean(1))*w[j]).mean(); o.zero_grad(); l.backward(); o.step(); sc.step()
        return (W0+D).detach(),b.detach()
    def score(W,b,f,m):
        z=(Z(f)@W.T+b); z[:,~data]=-99; z[:,NP]=-99; t=z.topk(3).indices; h=m.gather(1,t); return h[:,0].float(),h.any(1).float()
    for wd in(.05,.3,1.):
        r=score(*fit(wd,8,~va),F[va],Mk[va]); print('wd',wd,'val top1 %.3f top3 %.3f'%(r[0].mean(),r[1].mean()),flush=True)
        if best is None or r[1].mean()+r[0].mean()>best[0]: best=(r[1].mean()+r[0].mean(),wd)
    # drop photos that clearly don't show their label, judged by a model that never trained on them
    gid=torch.tensor([zlib.crc32(str(q).encode())%3 for q in KEY]); ok=torch.ones(len(F),dtype=bool)
    for g in range(3):
        W,b=fit(best[1],5,gid!=g); q=(Z(F[gid==g])@W.T+b).masked_fill(~data,-1e4).softmax(1); ok[gid==g]=(q*Mk[gid==g]).sum(1)>.015
    c2=(Mk&ok[:,None]).sum(0); rare=c2<30*len(views); ok|=(Mk&rare).any(1)
    print('dropped',int((~ok).sum()),'of',len(ok))
    va2=va&ok
    for nm,sub in(('all',~va),('cleaned',~va&ok)):
        r=score(*fit(best[1],8,sub),F[va],Mk[va]); print(nm,'val top1 %.3f top3 %.3f'%(r[0].mean(),r[1].mean()),flush=True)
    W,b=fit(best[1],10,ok)
    # items with no photos: use the base model's own category, with a bias that keeps it out of the way unless it is a strong match
    z=Z(F[::3])@W.T+b; ref=z[:,data].max(1).values
    for i in torch.where(~data)[0]:
        if W0[i].abs().sum()==0: b[i]=-99; continue
        W[i]=W0[i]; q=(z[:,i]*0+(Z(F[::3])@W0[i]))-ref; b[i]=-torch.quantile(q[:],.9985)
    f,M,kk=T; m=mask([x[0] for x in M]); z=Z(f)@W.T+b
    if 1 in views:
        z1=Z(T1)@W.T+b
        for n,q in(('middle only',z),('whole only',z1)): q=q.clone(); q[:,NP]=-99; h=m.gather(1,q.topk(3).indices); e=torch.tensor([x[2]=='oi' and x[3]==1 for x in M]); print(n,'everyday top1 %.3f top3 %.3f'%(h[e][:,0].float().mean(),h[e].any(1).float().mean()))
        z=(z.softmax(1)+z1.softmax(1)).log()
    z[:,NP]=-99; t=z.topk(3).indices; h=m.gather(1,t)
    for n,sel in dict(everyday=[x[2]=='oi' and x[3]==1 for x in M],everyday_multi=[x[2]=='oi' and x[3]>1 for x in M],swedish=[x[2]=='g' and x[0]!={'Not-Produce'} for x in M]).items():
        s=torch.tensor(sel); print(n,int(s.sum()),'top1 %.3f top3 %.3f'%(h[s][:,0].float().mean(),h[s].any(1).float().mean()))
    s=[i for i,x in enumerate(M) if x[2]=='oi' and x[3]==1]; import collections; R=collections.defaultdict(list)
    for i in s: R[oi[kk[i][3:]][1][0]].append((h[i,0].item(),h[i].any().item()))
    print({k:(len(v),*np.mean(v,0).round(2).tolist()) for k,v in sorted(R.items(),key=lambda a:np.mean(a[1],0)[1])})
    if os.path.exists('feat9.npz'):
        k9,f9=load(9); M9=[meta(x) for x in k9]; m9=mask([x[0] for x in M9]); z=Z(f9)@W.T+b; z[:,NP]=-99; h=m9.gather(1,z.topk(3).indices); e=torch.tensor([x[0]!={'Not-Produce'} for x in M9]); print('simulated scanner',int(e.sum()),'top1 %.3f top3 %.3f'%(h[e][:,0].float().mean(),h[e].any(1).float().mean()))
    torch.save(dict(W=W/sd,b=b-(W/sd)@mu,K=K,data=data),'head.pth')
