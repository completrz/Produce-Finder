"""python evalm.py head.pth ... : methi photos, 16 altered copies each, through the same scoring as the app"""
import sys,glob,random; A=sys.argv[1:]; sys.argv=['x','0']; import numpy as np,torch,timm,safeload,ast,os; from PIL import Image,ImageEnhance
torch.set_num_threads(3); src=open('exp9d.py').read().split("if __name__=='__main__':")[0]
P=sorted(glob.glob('../mt/t*.jpg'))+['../heb/fenugreek.png']; random.seed(5); V=[]
def view(im): 
    w,h=im.size; k=min(w,h); c=im.crop(((w-k)//2,(h-k)//2,(w+k)//2,(h+k)//2)).resize((224,224),Image.BICUBIC); return [c,im.resize((224,224),Image.BICUBIC)]   # rough stand-in for the app's two views
for f in P:
    im=Image.open(f).convert('RGB')
    for i in range(16):
        x=im
        if i: 
            w,h=x.size; k=random.uniform(.7,1); a=random.uniform(0,w*(1-k)); b=random.uniform(0,h*(1-k)); x=x.crop((int(a),int(b),int(a+w*k),int(b+h*k))).rotate(random.choice([0,90,180,270]),expand=True)
            for E in(ImageEnhance.Brightness,ImageEnhance.Color,ImageEnhance.Contrast): x=E(x).enhance(random.uniform(.7,1.3))
        V+=view(x)
T=torch.stack([torch.from_numpy(np.asarray(v).copy()).permute(2,0,1) for v in V]).float(); F=None
for a in A:
    g={}; exec(src.replace('head_v9_d.pth',a),g); n=g['n']
    with torch.inference_mode():
        if F is None: F=torch.cat([n.m((T[i:i+32]/255-.5)/.5) for i in range(0,len(T),32)])
        Z=torch.cat([n.heads(F[2*i:2*i+2]) for i in range(len(F)//2)])
    K=g['K']; Z=Z.clone(); Z[:,g['X']['Not-Produce']]=-99; r=(Z>Z[:,[g['X']['Fenugreek']]]).sum(1)+1
    print(a,' | '.join(f"{os.path.basename(f)[:-4]} 1st {int((r[j*16:j*16+16]==1).sum())} top3 {int((r[j*16:j*16+16]<=3).sum())} top5 {int((r[j*16:j*16+16]<=5).sum())}" for j,f in enumerate(P)),flush=True)
