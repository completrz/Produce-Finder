import sys,random,json; sys.path.insert(0,'t2'); from n9 import *; random.seed(12); np.random.seed(12); R=[]
c=[cut('heb/serrano.png',sat=34)]
im=Image.open('heb/serrano.png').convert('RGB')
for i in range(45): comp(c,i,f'syn9/h_serrano_{i}.jpg'); R.append([f'q/Serrano_h{i}',f'syn9/h_serrano_{i}.jpg',['Serrano'],'tr'])
json.dump(R,open('nB.json','w')); sheet([r[1] for r in R][::4],'t2/nB.png',12,130)
