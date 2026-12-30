"""Rough stand-ins for a checkout: scanner glass or steel plate behind the item, glare, plastic bag."""
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageChops
def plate(m,z):
    s=128; k=z.random(); g=np.linspace(0,1,s); a=np.add.outer(g*z.uniform(-1,1),g*z.uniform(-1,1)); n=np.random.default_rng(z.randrange(1<<30))
    if k<.5: b=z.uniform(12,50)+a*18+n.normal(0,2,(s,s)); t=(1,1,1.05)            # dark glass
    else: b=z.uniform(120,190)+a*35+n.normal(0,1,(s,1))*7+n.normal(0,2,(s,s)); t=(1,1,1.02)   # brushed steel
    im=Image.fromarray(np.clip(b[...,None]*np.array(t),0,255).astype(np.uint8)).resize((m,m),Image.BICUBIC); d=ImageDraw.Draw(im)
    if z.random()<.6:                                                                # scanner window and laser lines
        x,y,w=z.uniform(-.2,.6)*m,z.uniform(-.2,.6)*m,z.uniform(.3,.7)*m; d.rectangle((x,y,x+w,y+w*.7),fill=tuple([z.randint(5,35)]*3),outline=(150,150,155),width=max(1,m//90))
        if z.random()<.5:
            for _ in range(3): d.line((x,y+z.random()*w*.7,x+w,y+z.random()*w*.7),fill=(190,25,25),width=max(1,m//150))
    return im
def cutout(im):
    """mask of the item when the photo has a plain light border, else None"""
    s=im.resize((160,160),Image.BILINEAR); q=np.asarray(s).astype(int); e=np.concatenate([q[0],q[-1],q[:,0],q[:,-1]])
    if e.std(0).max()>9 or e.mean()<200: return None
    c=s.copy()
    for p in((0,0),(159,0),(0,159),(159,159)): ImageDraw.floodfill(c,p,(255,0,255),thresh=38)
    k=~(np.asarray(c)==(255,0,255)).all(-1)
    if not .08<k.mean()<.9: return None
    return Image.fromarray((k*255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1)).resize(im.size,Image.BILINEAR)
def place(im,z):
    w,h=im.size; m=int(max(w,h)*z.uniform(1.02,1.5)); n=plate(m,z); k=cutout(im); n.paste(im,(z.randint(0,m-w),z.randint(0,m-h)),k); return n
def light(im,z):
    w,h=im.size
    if z.random()<.35:                                                               # glare from ceiling lights
        g=Image.new('L',(w,h)); d=ImageDraw.Draw(g)
        for _ in range(z.randint(1,2)):
            x,y=z.uniform(0,w),z.uniform(0,h); d.ellipse((x-w*.13,y-h*.05,x+w*.13,y+h*.05),fill=z.randint(110,220))
        g=g.rotate(z.uniform(-40,40)).filter(ImageFilter.GaussianBlur(w*.03)); im=Image.composite(Image.new('RGB',(w,h),'white'),im,g)
    if z.random()<.3:                                                                # thin plastic bag: haze and creases
        g=Image.new('L',(w,h),z.randint(20,65)); d=ImageDraw.Draw(g)
        for _ in range(z.randint(8,22)):
            x,y=z.uniform(0,w),z.uniform(0,h); d.line((x,y,x+z.gauss(0,w*.25),y+z.gauss(0,h*.25)),fill=z.randint(90,200),width=z.randint(1,3))
        im=Image.composite(Image.new('RGB',(w,h),(245,245,245)),im,g.filter(ImageFilter.GaussianBlur(1.1)))
    if z.random()<.2: im=im.filter(ImageFilter.GaussianBlur(z.uniform(.4,1.3)))
    return im
