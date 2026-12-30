"""python evalD.py head ... : same test photos and same scoring for each head, plus altered copies of the hidden new photos"""
import sys,os,random,json; ARGS=sys.argv[1:]; sys.argv=['x','0']; import io,contextlib,numpy as np,torch,timm,safeload; from PIL import Image,ImageEnhance
with contextlib.redirect_stdout(io.StringIO()): import head9 as T
from head import *; import uvar; torch.set_num_threads(2)
P=json.load(open('../nD.json')); D={k[2:]:'../'+p for k,p,_,s in P}; Q={'honeydew':['HT_wk','HA_98','HA_97_2','HA_97_0','HB_112','HB_115','HC_78','HC_78_0'],'ataulfo':[k for k in D if k[0]=='A' and [r for r in P if r[0]=='q/'+k][0][3]=='te'],'bulb':['BO_49b0104f5c1','BO_70da40cb5a3','BO_258','BO_338ef7c1484','BO_210']}
Q['ataulfo'].append('heb'); D['heb']='../mt/ataulfo.png'; Q['cantaloupe']=['c1']; D['c1']='user/Cantaloupe.jpg'
if not os.path.exists('evalD.pt'):
    m=timm.create_model('tf_efficientnetv2_s.in21k',pretrained=False); m.load_state_dict(safeload.load('ev2s.pth')); m.reset_classifier(0); m.eval(); F={}
    for g in Q:
        for k in Q[g]:
            im=Image.open(D[k]).convert('RGB'); im.thumbnail((640,640)); V=[]
            for j in range(8):
                x=im; z=random.Random(k+str(j))
                if j:
                    w,h=x.size; a=z.uniform(.75,1); l=z.uniform(0,w*(1-a)); t=z.uniform(0,h*(1-a)); x=x.crop((int(l),int(t),int(l+w*a),int(t+h*a))).rotate(z.choice([0,90,180,270]),expand=True)
                    for E in(ImageEnhance.Brightness,ImageEnhance.Color): x=E(x).enhance(z.uniform(.7,1.25))
                V.append(uvar.views(x))
            with torch.inference_mode(): F[k]=[torch.cat([m(torch.stack([torch.from_numpy(np.asarray(v[i]).copy()).permute(2,0,1).float()/127.5-1 for v in V]))]) for i in(0,1)]
    torch.save(F,'evalD.pt')
F=torch.load('evalD.pt'); N={'honeydew':'Honeydew-Melon','ataulfo':'Ataulfo-Mango','bulb':'Bulb-Onion','cantaloupe':'Cantaloupe'}
WATCH=['Cantaloupe','Galia-Melon','Mango','Green-Onion','Leek','Papaya','Lemon','Garlic','Yellow-Onion','Pearl-Onion','Squash','Opo','Turnip','Watermelon','Asian-Pear','Cabbage']
for a in ARGS:
    h=torch.load(a,weights_only=True); W=torch.zeros(len(K),1280); b=torch.full((len(K),),-99.)
    for i,k in enumerate(h['K']): W[X[k]]=h['W'][i]; b[X[k]]=h['b'][i]
    new=[i for i,k in enumerate(K) if k not in h['K']]
    def sc(p,q): r=((p@W.T+b).softmax(1)+(q@W.T+b).softmax(1)).div(2).clamp(min=1e-6).log()+.2*(T.base(p)+T.base(q))/2; r[:,NP]=-99; r[:,new]=-99; return r
    print('=====',a); r=sc(T.T0,T.T1); hh=T.report(r,''); t=r.topk(3).indices; o=[]
    for k in WATCH:
        s=torch.tensor([m[0]=={k} and not m[3] for m in T.TM]); 
        if s.sum()>2: o.append(f"{k} {int(s.sum())}: {int((t[s][:,0]==X[k]).sum())}/{int((t[s]==X[k]).any(1).sum())}")
    print(' ',', '.join(o)); print('  wrongly first/top3:',{k:(int(sum(t[i,0]==X[k] and k not in m[0] for i,m in enumerate(T.TM))),int(sum((t[i]==X[k]).any() and k not in m[0] for i,m in enumerate(T.TM)))) for k in N.values()})
    for g in Q:
        for k in Q[g]:
            z=sc(*F[k]); i=X[N[g]]; rk=(z>z[:,[i]]).sum(1)+1; print(f"  {g:10} {k:16} 1st {int((rk==1).sum())} top3 {int((rk<=3).sum())} top5 {int((rk<=5).sum())} of 8 | "+', '.join(K[j] for j in z[0].topk(4).indices))
