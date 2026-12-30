import torch
d=torch.load('head_v9_d.pth',weights_only=True)
def mk(src,out,db=0.):
    e=torch.load(src,weights_only=True); K=d['K']; assert K==e['K']; i=K.index('Fenugreek'); o=[j for j in range(len(K)) if j!=i]
    r=dict(d); W=d['W'].clone(); b=d['b'].clone(); W[i]=e['W'][i]-e['W'][o].mean(0)+W[o].mean(0); b[i]=e['b'][i]-e['b'][o].mean()+b[o].mean()+db; r['W']=W; r['b']=b; torch.save(r,out)
mk('head_v9_e.pth','head_sw_e.pth'); mk('head_v9_hs15.pth','head_sw_hs15.pth'); mk('head_v9_hs38.pth','head_sw_hs38.pth')
for n,v in(('07',.7),('14',1.4)):
    for s in('e','hs15','hs38'): mk(f'head_v9_{s}.pth',f'head_sw_{s}_{n}.pth',v)
