import urllib.request as u,urllib.parse as q,concurrent.futures as cf,os
J=[]
for c in 'Bean Bitter_Gourd Bottle_Gourd Brinjal Broccoli Cabbage Capsicum Carrot Cauliflower Cucumber Papaya Potato Pumpkin Radish Tomato'.split():
    n=360 if c=='Bottle_Gourd' else 110
    J+=[('train',c,1+i*(1000//n)) for i in range(n)]+[('test',c,1+i*(200//(100 if c=='Bottle_Gourd' else 25))) for i in range(100 if c=='Bottle_Gourd' else 25)]
def g(j):
    s,c,i=j; o=f'vg/{s}__{c}__{i}.jpg'
    if os.path.exists(o): return 1
    for z in ('%04d',):
        for off in ((0,) if s=='train' else (0,1000,1200)):
            try:
                b=u.urlopen('https://huggingface.co/datasets/cc92yy3344/vegetable/resolve/main/'+q.quote(f'Vegetable Images/{s}/{c}/{z%(i+off)}.jpg'),timeout=30).read(); open(o,'wb').write(b); return 1
            except Exception as e: err=e
    return str(err)
with cf.ThreadPoolExecutor(24) as e: R=list(e.map(g,J))
import collections; print(collections.Counter(map(str,R)))
