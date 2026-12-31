import sys; sys.argv=['x','0']; import io,contextlib,random,os,numpy as np,torch,timm,safeload,uvar
from PIL import Image,ImageOps; torch.set_num_threads(4)
SRC={'W_heb':'../heb/white_onion.png','W_box':'../wo/277eb877.jpg','W_rows':'../wo/72387b24.jpg','W_husk':'../wo/d92a0975.jpg','W_top':'../wo/18b56728.jpg','S_heb':'../heb/sweet_onion.png','S_one':'../so/20a74297749e37bb.jpg','S_two':'../so/8b40a212f7d0f29a.jpg'}
if not os.path.exists('nE.pt'):
    m=timm.create_model('tf_efficientnetv2_s.in21k',pretrained=False); m.load_state_dict(safeload.load('ev2s.pth')); m.reset_classifier(0); m.eval(); out={}
    os.makedirs('ne',exist_ok=True)
    for k,p in SRC.items():
        im=Image.open(p).convert('RGB'); 
        if k=='W_top': im=im.crop((0,0,im.width,int(im.height*.6)))
        N=28 if 'heb' in k or k[0]=='S' else 20; im.save(f'ne/{k}.png'); V=[]
        for j in range(N):
            v=uvar.var(f'ne/{k}.png',j) 
            z=random.Random(k+str(j)+'c')
            if j and 'heb' not in k and k!='S_one' and k!='S_two' and z.random()<.7: # one onion or a few out of the pile
                w,h=v.size; a=z.uniform(.35,.8)*min(w,h); x,y=z.uniform(0,w-a),z.uniform(0,h-a); v=v.crop((int(x),int(y),int(x+a),int(y+a)))
            V.append(uvar.views(v))
        with torch.inference_mode(): out[k]=torch.stack([torch.cat([m(b) for b in torch.stack([torch.from_numpy(np.asarray(v[i]).copy()).permute(2,0,1).float()/127.5-1 for v in V]).split(16)]) for i in(0,1)])
    torch.save(out,'nE.pt'); print('features',{k:tuple(v.shape) for k,v in out.items()})
