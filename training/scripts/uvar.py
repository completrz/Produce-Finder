import random,numpy as np,torch,timm,safeload,scene,sys
from PIL import Image,ImageEnhance,ImageFilter
N=16; P=['Leek.jpg','Cantaloupe.jpg','Sweet-Potato.jpg','Opo.jpg','Opo2.webp']
def var(p,j):
    im=Image.open('user/'+p).convert('RGB'); im.thumbnail((640,640)); z=random.Random(p+str(j))
    if j==0: return im
    if j%2: im=scene.place(im,z)
    im=im.rotate(z.uniform(-35,35),Image.BILINEAR,expand=True,fillcolor=im.getpixel((2,2)))
    w,h=im.size; a=z.uniform(.72,1); x=z.uniform(0,w*(1-a)); y=z.uniform(0,h*(1-a)); im=im.crop((int(x),int(y),int(x+w*a),int(y+h*a)))
    im=ImageEnhance.Brightness(im).enhance(z.uniform(.6,1.15)); im=ImageEnhance.Color(im).enhance(z.uniform(.7,1.2)); t=np.asarray(im).astype(float)*[z.uniform(.9,1.1),1,z.uniform(.85,1.1)]; im=Image.fromarray(np.clip(t,0,255).astype(np.uint8)); return im.filter(ImageFilter.GaussianBlur(z.uniform(0,1.5)))
def views(im):
    w,h=im.size; a=min(w,h)*.9; q=np.asarray(im.resize((32,32),Image.BILINEAR)).astype(float); e=np.concatenate([q[0],q[-1],q[:,0],q[:,-1]]).mean(0).round().astype(int); m=max(w,h); n=Image.new('RGB',(m,m),tuple(map(int,e))); n.paste(im,((m-w)//2,(m-h)//2))
    return [im.resize((224,224),Image.BILINEAR,box=((w-a)/2,(h-a)/2,(w+a)/2,(h+a)/2)),n.resize((224,224),Image.BILINEAR)]
if __name__=='__main__':
    m=timm.create_model('tf_efficientnetv2_s.in21k',pretrained=False); m.load_state_dict(safeload.load('ev2s.pth')); m.reset_classifier(0); m.eval(); V=[views(var(p,j)) for p in P for j in range(N)]; o=[]
    with torch.inference_mode():
        for k in(0,1):
            x=torch.stack([torch.from_numpy(np.asarray(v[k]).copy()).permute(2,0,1).float()/127.5-1 for v in V]); o.append(torch.cat([m(b) for b in x.split(20)]))
    torch.save(o,'uvar.pt'); s=Image.new('RGB',(16*110,5*110)); [s.paste(v[1].resize((108,108)),(i%16*110,i//16*110)) for i,v in enumerate(V)]; s.save('uvar.png')
