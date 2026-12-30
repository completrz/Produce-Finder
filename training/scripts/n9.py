import json,glob,os,random,sys,numpy as np; from PIL import Image,ImageFilter,ImageEnhance
sys.path.insert(0,'t2'); from sheet import sheet; random.seed(3); np.random.seed(3)
X=[x[0] for x in json.load(open('t2/x5.json'))]
def cut(f,box=None,thr=38,green=False,sat=0):
    im=Image.open(f).convert('RGB'); im=im.crop(box) if box else im; a=np.asarray(im).astype(int); d=(255-a).max(2)>thr
    from scipy import ndimage as N
    if green: d=(a[...,1]-a[...,2]>14)&(a.max(2)<235)
    if sat: d=(a.max(2)-a.min(2))>sat
    d=N.binary_closing(N.binary_opening(d,iterations=1),iterations=4); l,n=N.label(d); d=N.binary_fill_holes(l==1+np.argmax(N.sum(d,l,range(1,n+1))))
    m=Image.fromarray((d*255).astype('uint8')).filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.GaussianBlur(1)); b=m.getbbox(); return im.crop(b),m.crop(b)
def bg(i):
    s=480; k=i%5; c=[(28,28,30),(150,152,155),(215,214,210),(120,88,60),(60,62,66)][k]; n=np.random.normal(0,1,(s,s,1))*random.uniform(2,7)
    a=np.full((s,s,3),c,float)+n+np.linspace(-1,1,s)[:,None,None]*random.uniform(-25,25)
    if k==3: a+=np.sin(np.arange(s)/random.uniform(4,11))[None,:,None]*7
    im=Image.fromarray(a.clip(0,255).astype('uint8'))
    if k in(0,4) and random.random()<.6:
        from PIL import ImageDraw; d=ImageDraw.Draw(im); w=random.randint(3,7)
        for q in range(-2,8): d.line((q*90,0,q*90+random.choice([0,140]),s),fill=tuple(int(v+random.randint(60,120)) for v in c),width=w)
        im=im.filter(ImageFilter.GaussianBlur(.8))
    return im
def comp(cs,i,o):
    b=bg(i)
    for _ in range(random.choice([1,1,1,2,3])):
        im,m=random.choice(cs); s=random.uniform(.6,1.15)*480/max(im.size); z=(max(8,int(im.width*s)),max(8,int(im.height*s*random.uniform(.85,1.2)))); im=im.resize(z,Image.LANCZOS); m=m.resize(z)
        im=ImageEnhance.Brightness(im).enhance(random.uniform(.65,1.35)); im=ImageEnhance.Color(im).enhance(random.uniform(.7,1.3)); r=random.uniform(0,360); im=im.rotate(r,expand=True,resample=Image.BICUBIC); m=m.rotate(r,expand=True,resample=Image.BICUBIC)
        p=(240-im.width//2+random.randint(-50,50),240-im.height//2+random.randint(-50,50)); sh=m.filter(ImageFilter.GaussianBlur(7)).point(lambda v:v*.35); b.paste((0,0,0),(p[0]+6,p[1]+8),sh); b.paste(im,p,m)
    b.save(o,quality=88)
if __name__=='__main__':
    w,h=Image.open('cm/7.jpg').size; ok=[cut('cm/7.jpg',(0,int(h*.12),w,h),green=True)]; ok[0][0].save('t2/okcut.png'); print(w,h,ok[0][0].size)
    for i in range(45): comp(ok,i,f'syn9/ok_{i}.jpg')
    R=[]
    def add(k,fs,te=5):
        for i,f in enumerate(fs): R.append(['q/'+k+'_'+f.replace('/','_'),f,[k],'te' if i%te==te-1 else 'tr'])
    J=lambda d,n:random.sample(sorted(glob.glob(d)),n)
    add('Aloe',sorted(glob.glob('al/*'),key=lambda x:int(x[3:-4]))[:75]); add('Indian-Bitter-Melon',sorted(glob.glob('bg/*'),key=lambda x:int(x[3:-4]))[:90])
    add('Sugarcane',sorted(J('sn/*',45))+sorted(J('sb/*',30))+sorted(J('sd/*',12))+[X[i] for i in(160,238,546,685)])
    add('Chinese-Okra',[f'syn9/ok_{i}.jpg' for i in range(45)]+['cm/0.jpg','cm/4.jpg','cm/8.jpg'],99)
    add('Bitter-Melon',[X[i] for i in(459,545,547,628,630,649,731,759,781,438,514,240,69,50,527,768)])
    json.dump(R,open('n9.json','w')); print(len(R)); sheet([r[1] for r in R if 'syn9' in r[1]],'t2/n9.png',15,110)
