"""Methi: many looks from three real photos and the store picture (close-ups, cut-out bunches, bunches rebuilt from foliage patches)."""
import sys,json,random,numpy as np; sys.path.insert(0,'t2'); from n9 import *; from PIL import ImageDraw,ImageOps; from scipy import ndimage as N
random.seed(21); np.random.seed(21)
def green(f,lo=0,box=None):
    im=Image.open(f).convert('RGB'); im=im.crop(box) if box else im; a=np.asarray(im).astype(int); d=(a[...,1]-a[...,2]>12)&(a[...,1]>=a[...,0]-6)&(a.max(2)>lo); d=N.binary_closing(N.binary_opening(d,iterations=1),iterations=5); l,n=N.label(d); d=N.binary_fill_holes(l==1+np.argmax(N.sum(d,l,range(1,n+1)))); m=Image.fromarray((d*255).astype('uint8')).filter(ImageFilter.GaussianBlur(1)); b=m.getbbox(); return im.crop(b),m.crop(b)
S={'s10':green('mt/src10.jpg',95),'s15':green('mt/src15.jpg',35,(0,262,384,575)),'s38':green('mt/src38.jpg',60),'heb':cut('heb/fenugreek.png',sat=34)}
def jit(im): 
    for E,a,b in((ImageEnhance.Brightness,.6,1.35),(ImageEnhance.Color,.6,1.3),(ImageEnhance.Contrast,.75,1.25)): im=E(im).enhance(random.uniform(a,b))
    return im
def warp(im,m,k=.18):
    w,h=im.size; q=lambda:(random.uniform(-k,k)*w/2,random.uniform(-k,k)*h/2); c=[(0,0),(0,h),(w,h),(w,0)]; Z=[q() for _ in c]; p=[v for a,z in zip(c,Z) for v in(a[0]+z[0],a[1]+z[1])]; r=random.uniform(0,360); f=random.random()<.5; o=[]
    for x in(im,m): x=x.transform((w,h),Image.QUAD,p,Image.BICUBIC); x=ImageOps.mirror(x) if f else x; o.append(x.rotate(r,expand=True,resample=Image.BICUBIC))
    return o
def close(s):
    im,m=S[s]; w,h=im.size; a=np.asarray(m)>128
    for _ in range(60):
        k=int(min(w,h)*random.uniform(.45,.95)); x=random.randint(0,w-k); y=random.randint(0,h-k)
        if a[y:y+k,x:x+k].mean()>.72: break
    z=im.crop((x,y,x+k,y+k)).rotate(random.choice([0,90,180,270])); z=ImageOps.mirror(z) if random.random()<.5 else z; return jit(z.resize((480,480),Image.LANCZOS))
def place(b,im,m,s,at):
    k=s*480/max(im.size); z=(max(6,int(im.width*k)),max(6,int(im.height*k))); im=im.resize(z,Image.LANCZOS); m=m.resize(z); p=(int(at[0]-z[0]/2),int(at[1]-z[1]/2)); b.paste((0,0,0),(p[0]+4,p[1]+7),m.filter(ImageFilter.GaussianBlur(5)).point(lambda v:v*.4)); b.paste(im,p,m)
def bunch(s,i):
    b=bg(i)
    for _ in range(random.choice([1,1,2])): im,m=warp(*S[s]); place(b,jit(im),m,random.uniform(.7,1.2),(240+random.randint(-60,60),240+random.randint(-60,60)))
    return b
def rebuilt(s,i):       # stems at one end, foliage patches layered over them
    b=Image.new('RGB',(480,480)); M=Image.new('L',(480,480)); im,m=S[s]; w,h=im.size; d=ImageDraw.Draw(b); dm=ImageDraw.Draw(M); base=np.array(random.choice([(120,150,60),(150,170,85),(95,130,50)]))
    for _ in range(random.randint(18,40)):
        x=240+random.gauss(0,16); y=random.randint(395,460); t=(240+random.gauss(0,75),random.randint(150,280)); c=tuple(int(v) for v in np.clip(base+random.randint(-25,25),0,255)); wd=random.randint(3,6); d.line((x,y,*t),fill=c,width=wd); dm.line((x,y,*t),fill=255,width=wd)
    a=np.asarray(m)>128
    for _ in range(random.randint(22,45)):
        k=int(min(w,h)*random.uniform(.22,.42)); 
        for _ in range(20):
            x=random.randint(0,w-k); y=random.randint(0,h-k)
            if a[y:y+k,x:x+k].mean()>.6: break
        e=Image.new('L',(k,k)); ImageDraw.Draw(e).ellipse((2,2,k-2,k-2),fill=255); mm=Image.fromarray(np.minimum(np.asarray(m.crop((x,y,x+k,y+k))),np.asarray(e))).filter(ImageFilter.GaussianBlur(1)); t=random.randint(75,125); r=random.uniform(0,360)
        q=ImageEnhance.Brightness(im.crop((x,y,x+k,y+k))).enhance(random.uniform(.75,1.2)).resize((t,t),Image.LANCZOS).rotate(r); mm=mm.resize((t,t)).rotate(r); at=(int(240+random.gauss(0,72)-t/2),int(185+random.gauss(0,62)-t/2)); b.paste(q,at,mm); M.paste(255,at,mm)
    o=bg(i); z,mz=warp(b,M,.1); place(o,jit(z),mz,random.uniform(.95,1.35),(240+random.randint(-40,40),240+random.randint(-40,40))); return o
if __name__=='__main__':
    R=[]
    for s in S:
        for i in range(48):
            x=(close(s) if i%3==0 else bunch(s,i) if i%3==1 else rebuilt(s,i)); x=x.filter(ImageFilter.GaussianBlur(random.uniform(0,1.3))) if random.random()<.35 else x; f=f'syn9/me_{s}_{i}.jpg'; x.save(f,quality=random.randint(60,92)); R.append([f'q/ME_{s}_{i}',f,['Fenugreek'],'tr'])
    json.dump(R,open('nC.json','w')); sheet([r[1] for r in R][::4],'t2/nC.png',12,140)
