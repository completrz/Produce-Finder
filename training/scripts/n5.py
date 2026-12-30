import json,glob,os,re,random,numpy as np
from PIL import Image
sp=json.load(open('t2/sp.json')); mo=[r[0] for r in json.load(open('t2/more.json'))]; kk=json.load(open('t2/kk.json'))
Bn=[sp[i] for i in(6,14,18,40,42,55,58)]+[mo[i] for i in(8,12,14,16,19)]; hold={sp[40],sp[55],mo[16],mo[8]}
R=[['n/'+os.path.basename(f),f,['Boniato'],'te' if f in hold else 'tr'] for f in Bn]
M={'Bitter_Gourd':['Bitter-Melon'],'Bottle_Gourd':['Opo'],'Brinjal':['Aubergine'],'Broccoli':['Broccoli'],'Cabbage':['Cabbage'],'Capsicum':['Green-Bell-Pepper','Orange-Bell-Pepper','Red-Bell-Pepper','Yellow-Bell-Pepper'],'Carrot':['Carrots'],'Cauliflower':['Cauliflower'],'Cucumber':['Cucumber'],'Papaya':['Papaya'],'Potato':['Potato'],'Pumpkin':['Pumpkin'],'Radish':['Radish','Daikon'],'Tomato':['Beef-Tomato','Regular-Tomato','Vine-Tomato','Roma','Cherry-Tomato']}
for c,l in M.items():
    f=sorted(glob.glob(f'vg/train__{c}__*')); random.Random(1).shuffle(f); R+=[['n/'+os.path.basename(x),x,l,'tr'] for x in f[:240 if c=='Bottle_Gourd' else 55]]
for i in(1,2,3,5,6,7,8,11,12,13,14,20,21,23,24,28,29,30): R.append(['n/'+os.path.basename(kk[i][1]),kk[i][1],[kk[i][0]],'tr'])
f=sorted(glob.glob('cg/6_*')); random.Random(2).shuffle(f); R+=[['c/'+os.path.basename(x),x,['Opo'],'te'] for x in f[:90]]
G='ds/GroceryStoreDataset/dataset/'; src=[l.split(',')[0].strip() for l in open(G+'train.txt')]; src=[G+l for l in src if '/Sweet-Potato_' in l]; src+=[x for i,x in enumerate(sp) if i in(2,21,22,31,33,37,104,121)]+[mo[i] for i in(27,41)]
z=random.Random(3); print('recolour',len(src))
for x in src:       # orange-brown skin to the magenta of a boniato
    im=Image.open(x).convert('RGB'); im.thumbnail((400,400)); a=np.asarray(im.convert('HSV')).astype(int).copy(); h=a[...,0]; k=((h<30)|(h>245))&(a[...,1]>45); a[...,0]=np.where(k,(z.randint(232,244)+(np.where(h>200,h-256,h)-12)//4)%256,h); a[...,1]=np.where(k,np.clip(a[...,1]*z.uniform(.75,1.05),0,255),a[...,1]); a[...,2]=np.where(k,a[...,2]*z.uniform(.7,.95),a[...,2])
    o='syn/'+os.path.basename(x); Image.fromarray(a.astype(np.uint8),'HSV').convert('RGB').save(o,quality=90); R.append(['n/syn_'+os.path.basename(x),o,['Boniato'],'tr'])
json.dump(R,open('n5.json','w')); print(len(R))
import sys; sys.path.insert(0,'t2'); from sheet import sheet; sheet(Bn+sorted(glob.glob('syn/*'))[:36],'t2/bn.png',16,110)
relabel=dict([(os.path.basename(f),1) for f in Bn]); json.dump(list(relabel),open('relabel.json','w'))
