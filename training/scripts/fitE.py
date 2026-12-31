import sys; sys.argv=['x','0']; import io,contextlib,os,time
os.environ.update(SW='1.01',OK='8',NAME='E')
import torch; torch.set_num_threads(2)
with contextlib.redirect_stdout(io.StringIO()): import head9 as T
from head import *
NW=['White-Onion','Sweet-Onion']; ni=[X[k] for k in NW]
d=torch.load('head_swD5.pth',weights_only=True); W=torch.zeros(len(K),1280); b=torch.full((len(K),),-99.); miss=[k for k in K if k not in d['K']]; print('new',miss)
for i,k in enumerate(d['K']): W[X[k]]=d['W'][i]; b[X[k]]=d['b'][i]
E=torch.load('nE.pt'); F=T.F; Mk=T.Mk.clone(); w=T.w.clone()
gen=torch.tensor([{'Yellow-Onion','Red-Onion','Shallot'}<=s for s in T.S]); Mk[gen]|=mask([set(NW)])[0]; print('generic onion photos',int(gen.sum()))
on=torch.tensor([bool(s&{'Yellow-Onion','Red-Onion','Shallot','Garlic','Pearl-Onion','Bulb-Onion','Mushroom','Turnip','Green-Onion'}) for s in T.S])
rs=torch.Generator().manual_seed(1); keep=on|(torch.rand(len(F),generator=rs)<.35); F=F[keep]; Mk=Mk[keep]; w=w[keep]*torch.where(on[keep],1.,1/.35)
L=F@W.T+b; sd=F.std(0)+1e-3
def fit(hold,NWT,reg=.02,ep=350):
    ks=[k for k in E if k!=hold]; f=torch.cat([E[k].reshape(-1,1280) for k in ks]); c=torch.cat([torch.full((E[k][0].shape[0]*2,),ni[k[0]=='S']) for k in ks]); nsrc={q:sum(k[0]==q for k in ks) for q in'WS'}
    wn=torch.cat([torch.full((E[k][0].shape[0]*2,),1/(nsrc[k[0]]*E[k][0].shape[0]*2)) for k in ks])*NWT*w.mean()
    Ln=f@W.T+b; y=X['Yellow-Onion']; W0=W[y].repeat(2,1)*.7; D=torch.zeros(2,1280,requires_grad=True); bb=torch.full((2,),b[y].item()-2,requires_grad=True); o=torch.optim.LBFGS([D,bb],max_iter=60,history_size=10,line_search_fn='strong_wolfe')
    def loss(FF,LL,M,ww):
        z=LL.clone(); z[:,ni]=FF@(W0+D/sd).T+bb; lp=z.log_softmax(1); return -(torch.logsumexp(lp.masked_fill(~M,-1e4),1)*ww).sum()
    Mn=torch.zeros(len(f),len(K),dtype=torch.bool); Mn[range(len(f)),c]=True
    def cl(): o.zero_grad(); l=loss(F,L,Mk,w)+loss(f,Ln,Mn,wn)+reg*NWT*w.mean().item()*(D**2).sum(); l.backward(); return l
    o.step(cl); W2=W.clone(); b2=b.clone(); W2[ni]=(W0+D/sd).detach(); b2[ni]=bb.detach(); return W2,b2
def sc(W,b,p,q): r=((p@W.T+b).softmax(1)+(q@W.T+b).softmax(1)).div(2).clamp(min=1e-6).log()+.2*(T.base(p)+T.base(q))/2; r[:,NP]=-99; return r
def show(W,b,ks):
    for k in ks:
        z=sc(W,b,*E[k]); i=ni[k[0]=='S']; r=(z>z[:,[i]]).sum(1)+1; print('   hidden',k,'1st %d top3 %d top5 %d of %d'%((r==1).sum(),(r<=3).sum(),(r<=5).sum(),len(r)),[K[j] for j in z[0].topk(4).indices])
m=mask([x[0] for x in T.TM]); r0=sc(W,b,T.T0,T.T1); r0[:,ni]=-99
def rep(r,n):
    h=m.gather(1,r.topk(5).indices)
    for a,s in {'everyday':[x[2]=='oi' and x[4]==1 and not x[3] for x in T.TM],'store':[x[2]=='g' and x[0]!={'Not-Produce'} for x in T.TM],'public':[x[2]=='p' for x in T.TM],'yellow onion':[x[0]=={'Yellow-Onion'} and x[2]in('g','oi','p') for x in T.TM],'garlic':[x[0]=={'Garlic'} for x in T.TM],'shallot/red/bulb':[len(x[0])==1 and bool(x[0]&{'Shallot','Red-Onion','Bulb-Onion','Pearl-Onion'}) for x in T.TM]}.items():
        s=torch.tensor(s); print('  ',n,a,int(s.sum()),[round(h[s][:,:j].any(1).float().mean().item(),3) for j in(1,3,5)])
rep(r0,'before')
if __name__=='__main__':
    wt=float(os.environ['WT']); t=time.time(); print('weight',wt)
    for k in E: show(*fit(k,wt),[k])
    W2,b2=fit(None,wt); r=sc(W2,b2,T.T0,T.T1); rep(r,'after'); t5=r.topk(5).indices
    for i,k in zip(ni,NW): print('  ',k,'wrongly 1st',int(((t5[:,0]==i)).sum()),'of',len(t5),'from',__import__('collections').Counter('/'.join(sorted(T.TM[j][0]))[:30] for j in torch.where(t5[:,0]==i)[0].tolist()).most_common(5))
    torch.save(dict(W=W2,b=b2,K=K,data=torch.ones(len(K),dtype=torch.bool)),f'head_E{wt:g}.pth'); print(round(time.time()-t),'s')
