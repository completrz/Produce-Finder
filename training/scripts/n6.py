import json,glob,os,re,numpy as np,collections,sys
from PIL import Image
X=[x[0] for x in json.load(open('t2/x3.json'))]; Z,S=json.load(open('t2/zs.json')); XM=json.load(open('t2/x3.json'))
def flat(f):
    a=np.asarray(Image.open(f).convert('RGB').resize((40,40))).astype(int); e=np.concatenate([a[:6,:6].reshape(-1,3),a[:6,-6:].reshape(-1,3),a[-6:,:6].reshape(-1,3),a[-6:,-6:].reshape(-1,3)]); return (e.max(1)-e.min(1)).mean()<26 and (e[:,1]-e[:,0]).mean()<6 and e.std(0).max()<38
C={'Indian-Eggplant':[X[i] for i in(365,377,383,394,443,449,481,482,417)],'Chinese-Eggplant':[X[i] for i in(368,372,374,378,380,381,391,392,395,398,399,402,405,406,415,416,419,421,422,423,428,430,431,442,448,451,453,454,463,464,470,471,477,480)],
'Chinese-Okra':[X[i] for i in(492,494,504,507,515)]+[f for f in sorted(glob.glob('lq2/1_*')) if flat(f)],'Anaheim':[X[i] for i in(226,209,125,174,172,96,103,148,151,189,193,195,199)]+[S[i] for i in(0,2,3,6)],
'Aloe':[X[i] for i in(2,10,32,44,49,65,70,71,73,78,79,82,83,84,85,86,89,91,42)],'Calabaza':[Z[i] for i in(14,15,26,94,100,181,232,233,239)],'Napa':[X[i] for i in(549,550,552,554,555,565,566,561,340)],'Plantain':[X[i] for i in(577,583)],'Chayote':[X[i] for i in(357,358,360,361)],'Bok-Choy':[X[i] for i in(257,260,351)]}
for f in sorted(glob.glob('bj/1_*')):
    a=np.asarray(Image.open(f).convert('RGB').resize((64,64))).astype(int)[16:48,16:48]
    if ((a[...,0]-a[...,1]>25)&(a[...,2]-a[...,1]>25)).mean()>.3: C['Indian-Eggplant'].append(f)
have={os.path.basename(f) for f,_,_ in json.load(open('pdkeep.json'))+json.load(open('pdnew.json'))}
R=[];RL={b:'Boniato' for b in json.load(open('relabel.json'))}
for k,fs in C.items():
    for i,f in enumerate(dict.fromkeys(fs)):
        b=os.path.basename(f); 
        if k in('Napa','Plantain','Chayote','Bok-Choy') and b in have: continue
        if '/img/' in f or b in have: RL[b]=k
        R.append(['m/'+k+'_'+b,f,[k],'te' if i%5==4 else 'tr'])
for i in(5,7): RL[os.path.basename(S[i])]=None
json.dump(R,open('n6.json','w')); json.dump(RL,open('relabel6.json','w')); print(len(R),collections.Counter((r[2][0],r[3]) for r in R))
sys.path.insert(0,'t2'); from sheet import sheet; sheet(C['Chinese-Okra']+C['Indian-Eggplant'],'t2/n6.png',15,90)
