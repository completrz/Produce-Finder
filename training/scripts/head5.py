# final classifier: everyday photos (cleaned), store photos, clean produce sets, public-domain photos
import sys,os; NOWEB=True; BW=float(os.environ.get('BW','1')); sys.argv=['x','0']; import json,zlib,collections,numpy as np,torch
from head import *; import want21,newmap
PX='../'
def L(n): d=np.load(n); return list(d['k']),torch.nn.functional.normalize(torch.from_numpy(d['f'].astype(np.float32)),dim=1),torch.from_numpy(d['f'].astype(np.float32))
sr=torch.load(PX+'sgrare.pt'); low={i for j,(i,r) in enumerate(sr['R']) if max(sr['g'][j,sr['ks'].index(k)] for k in r)<sr['b'][j]}
print('weak-item everyday photos judged not raw produce:',len(low),'of',len(sr['R']))
NS={k:s for k,p,s in newmap.rows()}
rows=[]  # (view, key, set, split, source, F)
def add(v,ks,F,info): rows.append((v,ks,F,[info(k) for k in ks]))
RL=set(json.load(open(PX+'relabel.json')))
def iold(k):
    s,sp,src,n=meta(k)
    if k[3:]+'.jpg' in RL: return {'Boniato'},'x',src,False,1
    return s,sp,src,(k.startswith('oi/') and k[3:] in low),n
def inew(k): return NS[k],('te' if zlib.crc32(k.encode())%8==0 else 'tr'),k[0],False,1
for v in(0,1,2): k,n,f=L(f'feat{v}.npz'); add(v,k,f,iold); k,n,f=L(f'feat{v}n.npz'); add(v,k,f,inew)
if os.path.exists('feat0p.npz'):
    PK={'p/'+os.path.basename(f):set(a) for f,a,_ in json.load(open(PX+'pdkeep.json'))+json.load(open(PX+'pdnew.json'))}
    def ip(k):
        s={x for x in PK[k] if x in X}
        if k[2:] in RL: return {'Boniato'},'x','p',False,1
        return s,('te' if zlib.crc32(k.encode())%8==0 else 'tr'),'p',not s,len(s)
    for v in(0,1,2): k,n,f=L(f'feat{v}p.npz'); add(v,k,f,ip); k,n,f=L(f'feat{v}q.npz'); add(v,k,f,ip)
N5={k:(set(l),sp) for k,_,l,sp in json.load(open(PX+'n5.json'))}
for v in (0,1,2,3): k,n,f=L(f'feat{v}5.npz'); add(v,k,f,lambda k:(N5[k][0],N5[k][1],{'c':'c'}.get(k[0],'b' if N5[k][0]=={'Boniato'} else 'n'),False,1))
# test photos: whole+middle; drop training photos that are near-copies of any test photo (new sets reuse public photos)
nz=lambda f:torch.nn.functional.normalize(f,dim=1)
TE=[]
for a,b in ((0,1),(1,0)):
    pass
v0=[r for r in rows if r[0]==0]; v1=[r for r in rows if r[0]==1]
T0=[];T1=[];TM=[];TK=[]
for r0,r1 in zip(v0,v1):
    p1={k:i for i,k in enumerate(r1[1])}
    ix=[i for i,m in enumerate(r0[3]) if m[1]=='te' and m[0]]; T0.append(r0[2][ix]); T1.append(r1[2][[p1[r0[1][i]] for i in ix]]); TM+=[r0[3][i] for i in ix]; TK+=[r0[1][i] for i in ix]
T0,T1=torch.cat(T0),torch.cat(T1); q=nz(T1); dup=set()
for r in v1:
    if not r[1][0].startswith(('f/','r/','p/','n/','c/')): continue
    tr=[i for i,m in enumerate(r[3]) if m[1]=='tr'];
    if not tr: continue
    s=(nz(r[2][tr])@q.T).amax(1); dup|={r[1][tr[i]] for i in torch.where(s>.93)[0].tolist()}
__name__=='__main__' and print('near-copies of test photos removed from training:',len(dup))
F=[];S=[];SRC=[];KEY=[]
for v,ks,f,M in rows:
    ix=[i for i,m in enumerate(M) if m[1]=='tr' and m[0] and not m[3] and ks[i] not in dup and not (NOWEB and m[2] in 'fr')]; F.append(f[ix]); S+=[M[i][0] for i in ix]; SRC+=[M[i][2] for i in ix]; KEY+=[ks[i] for i in ix]
F=torch.cat(F); Mk=mask(S); cnt=(Mk.float()/Mk.sum(1,keepdim=True)).sum(0)/3; data=cnt>=1.5
print('train rows',len(F),'items without photos:',[K[i] for i in range(len(K)) if not data[i]],'under 25:',{K[i]:int(cnt[i]) for i in range(len(K)) if data[i] and cnt[i]<25})
mu,sd=F.mean(0),F.std(0)+1e-3; Z=lambda f:(f-mu)/sd; hw=torch.from_numpy(H['w']); hb=torch.from_numpy(H['b']); hw0=hw-hw.mean(0); W0=torch.zeros(len(K),F.shape[1])
for a,i in X.items():
    if a in want21.SYN: W0[i]=hw0[want21.SYN[a]].mean(0)
W0=W0*sd; W0=W0*(3/(Z(F[::7])@W0.T).std(0).clamp(min=1e-3)[:,None]).clamp(max=25)
w=(Mk.float()/cnt.clamp(min=15)**.5).sum(1)/Mk.sum(1); w=w/w.mean()*torch.tensor([{'oi':.7,'g':1.,'f':1.,'r':1.2,'p':1.,'n':1.,'b':BW}[s] for s in SRC])
fold=torch.tensor([zlib.crc32(('v'+k).encode())%10 for k in KEY])
def fit(sub,ep,wd=.5):
    torch.manual_seed(0); D=torch.zeros_like(W0,requires_grad=True); b=torch.zeros(len(K),requires_grad=True); ix=torch.where(sub)[0]; o=torch.optim.AdamW([D,b],1e-3,weight_decay=wd); sc=torch.optim.lr_scheduler.OneCycleLR(o,4e-3,total_steps=ep*(len(ix)//256)+1)
    for e in range(ep):
        for j in ix[torch.randperm(len(ix))][:len(ix)//256*256].split(256):
            lp=(torch.nn.functional.dropout(Z(F[j]),.4)@(W0+D).T+b).masked_fill(~data,-1e4).log_softmax(1); p=torch.logsumexp(lp.masked_fill(~Mk[j],-1e4),1); l=(-(.93*p+.07*lp[:,data].mean(1))*w[j]).mean(); o.zero_grad(); l.backward(); o.step(); sc.step()
    return (W0+D).detach(),b.detach()
def base(f):
    z=f@hw.T+hb; o=torch.full((len(f),len(K)),float('nan'))
    for k,v in want21.SYN.items(): o[:,X[k]]=torch.logsumexp(z[:,v],1)
    ms=o.isnan(); m=o.masked_fill(ms,0).sum(1,keepdim=True)/(~ms).sum(1,keepdim=True); return torch.where(ms,m,o)-m
def nodata(W,b):
    z=Z(F[::5])@W.T+b; ref=z[:,data].max(1).values
    for i in torch.where(~data)[0]:
        if W0[i].abs().sum()==0: b[i]=-99; continue
        W[i]=2*W0[i]; b[i]=-torch.quantile(Z(F[::5])@W[i]-ref,.998)
    return W,b
def fuse(W,b,a0,a1,a=.2):
    p=((Z(a0)@W.T+b).softmax(1)+(Z(a1)@W.T+b).softmax(1)).div(2).clamp(min=1e-6).log(); r=p+a*(base(a0)+base(a1))/2; r[:,NP]=-99; return r
def report(r,name):
    m=mask([x[0] for x in TM]); h=m.gather(1,r.topk(5).indices); ck=torch.tensor([x[2]=='oi' and x[4]==1 for x in TM]); lw=torch.tensor([x[3] for x in TM])
    for n,s in {'everyday':ck,'everyday, not-raw removed':ck&~lw,'store':torch.tensor([x[2]=='g' and x[0]!={'Not-Produce'} for x in TM]),'clean sets':torch.tensor([x[2] in 'fr' for x in TM]),'public domain':torch.tensor([x[2]=='p' for x in TM]),'opo, unseen source':torch.tensor([x[2]=='c' for x in TM]),'boniato held out':torch.tensor([x[2]=='b' for x in TM]),'sweet potato':torch.tensor([x[0]=={'Sweet-Potato'} and not x[3] for x in TM])}.items():
        if s.sum(): print(name,'|',n,int(s.sum()),[round(h[s][:,:j].any(1).float().mean().item(),3) for j in(1,3,5)])
    return h
def user(r,name):
    G=['Leek','Cantaloupe','Boniato','Opo','Opo']; t=r.topk(5).indices
    for g,n in enumerate(['Leek','Cantaloupe','Boniato','Opo','Opo (new file)']):
        y=t[g*16:g*16+16]; h=y==X[G[g]]; print(name,'YOURS',n,'as sent:',[K[j] for j in y[0]],'| 16 altered: 1st %d, top3 %d, top5 %d'%(h[:,0].sum(),h[:,:3].any(1).sum(),h.any(1).sum()))
if __name__=='__main__':
    U=torch.load('uvar.pt'); o=torch.load('head_v4.pth',weights_only=True); OW=torch.zeros(len(K),1280); Ob=torch.full((len(K),),-99.)
    for i,k in enumerate(o['K']): OW[X[k]]=o['W'][i]; Ob[X[k]]=o['b'][i]
    def old(a,c): r=((a@OW.T+Ob).softmax(1)+(c@OW.T+Ob).softmax(1)).div(2).clamp(min=1e-6).log()+.2*(base(a)+base(c))/2; r[:,NP]=-99; r[:,X['Boniato']]=-99; return r
    report(old(T0,T1),'LIVE'); user(old(*U),'LIVE')
    W,b=nodata(*fit(torch.ones(len(F),dtype=bool),8)); r=fuse(W,b,T0,T1); h=report(r,'NEW'); user(fuse(W,b,*U),'NEW')
    R=collections.defaultdict(list); h0=mask([x[0] for x in TM]).gather(1,old(T0,T1).topk(5).indices)
    for i,x in enumerate(TM):
        if len(x[0])==1 and not x[3] and x[2]!='c': R[next(iter(x[0]))].append((h0[i,:3].any().item(),h[i,:3].any().item()))
    print('items that moved',{k:(len(v),*np.mean(v,0).round(2).tolist()) for k,v in R.items() if len(v)>8 and abs(np.subtract(*np.mean(v,0)))>.04})
    torch.save(dict(W=W/sd,b=b-(W/sd)@mu,K=K,data=data),'head_v5_%g.pth'%BW)
