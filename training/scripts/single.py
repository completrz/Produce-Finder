import json,random,os,torch,numpy as np,sys; sys.path.insert(0,'.'); import sg
oi=json.load(open('oi/oi.json')); random.seed(5); G='ds/GroceryStoreDataset/dataset/'
f=[('oi/'+i,f'oi/img/{i}.jpg') for i in oi if os.path.exists(f'oi/img/{i}.jpg')]; f=random.sample(f,330)+random.sample([('g/'+l.split(',')[0].strip(),G+l.split(',')[0].strip()) for l in open(G+'train.txt')],130)+random.sample([(k,p) for k,p,_,_ in json.load(open('n5.json')) if k[0]=='n' and 'syn' not in k],90)
A=['a photo of one single fruit or vegetable','a hand holding one fruit or vegetable','one piece of produce on a table']; B=['a photo of a big pile of many fruits or vegetables','a box full of many of the same vegetable at a market','lots of fruits together']
T=sg.text(A+B); S=sg.emb([x[1] for x in f],1).float()@T.T; d=S[:,:3].max(1).values-S[:,3:].max(1).values
json.dump([(k,float(v),p) for (k,p),v in zip(f,d)],open('t2/single.json','w')); print(np.quantile(d.numpy(),[.1,.25,.5,.75,.9]))
from PIL import Image; sys.path.insert(0,'t2'); from sheet import sheet; o=d.argsort().tolist(); q=o[::11]; sheet([f[i][1] for i in q],'t2/single.png',17,100,['%.3f'%d[i] for i in q])
