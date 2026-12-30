import sys,random,json,glob; sys.path.insert(0,'t2'); from n9 import *; random.seed(11); np.random.seed(11)
R=[]
for k,f,n in (('Fenugreek','fenugreek',60),('Anaheim','anaheim',40),('Calabaza','calabaza',40),('Plantain','plantain',30),('Bitter-Melon','bitter_melon',45)):
    c=[cut(f'heb/{f}.png',sat=34)]; print(f,c[0][0].size)
    for i in range(n): comp(c,i,f'syn9/h_{f}_{i}.jpg'); R.append([f'q/{k}_h{i}',f'syn9/h_{f}_{i}.jpg',[k],'tr'])
json.dump(R,open('nA.json','w')); sheet([r[1] for r in R][::5],'t2/nA.png',12,130)
sheet(sorted(glob.glob('heb/*.png')),'t2/hb.png',12,150); print([Image.open(x).size for x in sorted(glob.glob('heb/*.png'))])
