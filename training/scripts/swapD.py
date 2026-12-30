import torch,sys; sys.argv=['x','0']; from head import K,X
d=torch.load('head_sw_e_07.pth',weights_only=True)
def mk(src,out,rows):
    e=torch.load(src,weights_only=True); assert e['K']==K; W=torch.zeros(len(K),1280); b=torch.zeros(len(K)); old={k:i for i,k in enumerate(d['K'])}
    o=[k for k in K if k in old and k not in rows]; oi=[old[k] for k in o]; ei=[X[k] for k in o]; mW=d['W'][oi].mean(0)-e['W'][ei].mean(0); mb=d['b'][oi].mean()-e['b'][ei].mean()
    for i,k in enumerate(K): W[i],b[i]=(e['W'][i]+mW,e['b'][i]+mb) if k in rows else (d['W'][old[k]],d['b'][old[k]])
    torch.save(dict(W=W,b=b,K=K,data=e['data']),out)
R3=['Honeydew-Melon','Ataulfo-Mango','Bulb-Onion']
mk('head_v9_Df.pth','head_swD3.pth',R3); mk('head_v9_Df.pth','head_swD5.pth',R3+['Mango','Green-Onion'])
for h in('HA','HB'): mk(f'head_v9_D{h}.pth',f'head_swD5{h}.pth',R3+['Mango','Green-Onion'])
