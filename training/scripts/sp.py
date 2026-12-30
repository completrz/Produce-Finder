import json,sys; sys.path.insert(0,'t2'); from sheet import sheet
import os
f=[]
oi=json.load(open('oi/oi.json')); f+=[f'oi/img/{i}.jpg' for i,(s,l) in oi.items() if any('weet' in a for a in l)]
for n in('pdgot.json',): f+=[r[0] for r in json.load(open(n)) if 'Sweet-Potato' in r[1]]
f+=[r[0] for r in json.load(open('t2/ti.json')) if r[1]==['Sweet-Potato']]
f=[x for x in dict.fromkeys(f) if os.path.exists(x)]; json.dump(f,open('t2/sp.json','w')); print(len(f)); sheet(f[:170],'t2/sp1.png',17,108); sheet(f[170:340],'t2/sp2.png',17,108) if len(f)>170 else 0
k=[(r[1][0],r[0]) for r in json.load(open('t2/tikeep.json'))]; k.sort(); sheet([b for a,b in k],'t2/ti.png',17,108,[f'{i} {a}' for i,(a,b) in enumerate(k)]); json.dump(k,open('t2/kk.json','w')); print(len(k))
