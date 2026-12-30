# turn every photo into features with the frozen base model. usage: feat.py VIEW (0 = centre crop, 1.. = random crops)
import sys,json,os,random,time,numpy as np,torch,timm,safeload
from PIL import Image,ImageEnhance
from torch.utils.data import Dataset,DataLoader
sys.path.insert(0,'.'); import scene; V=int(sys.argv[1]); O='../oi/'; G='../ds/GroceryStoreDataset/dataset/'
def files():
    f=[('oi/'+i,O+f'img/{i}.jpg') for i in sorted(json.load(open(O+'oi.json')))]
    for s in('train','val','test'):
        f+=[('g/'+l.split(',')[0].strip(),G+l.split(',')[0].strip()) for l in open(G+s+'.txt')]
    return [x for x in f if os.path.exists(x[1])]
class DS(Dataset):
    def __init__(s,f): s.f=f
    def __len__(s): return len(s.f)
    def __getitem__(s,i):
        k,p=s.f[i]; im=Image.open(p); im.draft('RGB',(320,320)); im=im.convert('RGB'); w,h=im.size
        if V==9: z=random.Random(k); im=scene.light(scene.place(im,z),z); w,h=im.size
        if V in(1,9):   # whole photo, padded to a square with its own border colour (same in the app)
            q=np.asarray(im.resize((32,32),Image.BILINEAR)).astype(float); e=np.concatenate([q[0],q[-1],q[:,0],q[:,-1]]).mean(0).round().astype(int)
            m=max(w,h); n=Image.new('RGB',(m,m),tuple(int(c) for c in e)); n.paste(im,((m-w)//2,(m-h)//2)); im=n; w=h=m
        elif 1<V<9 and random.Random(k+str(V)).random()<.55:   # item on a checkout scanner
            im=scene.place(im,random.Random(k+'z'+str(V))); w,h=im.size
        if V in(1,9): b=(0,0,w,h)
        elif V==0: a=min(w,h)*.9; x=(w-a)/2; y=(h-a)/2; b=(x,y,x+a,y+a)
        else:
            r=random.Random(k+str(V)); a=min(w,h)*r.uniform(.6,1); x=r.uniform(0,w-a); y=r.uniform(0,h-a); b=(x,y,x+a,y+a)
        im=im.resize((224,224),Image.BICUBIC if V>1 else Image.BILINEAR,box=b)
        if 1<V<9:
            if r.random()<.5: im=im.transpose(Image.FLIP_LEFT_RIGHT)
            im=im.rotate(r.uniform(-20,20),Image.BILINEAR)
            for E in(ImageEnhance.Brightness,ImageEnhance.Contrast,ImageEnhance.Color): im=E(im).enhance(r.uniform(.7,1.3))
            im=scene.light(im,r)
        return torch.from_numpy(np.asarray(im).copy()).permute(2,0,1)
if __name__=='__main__':
    f=files(); NEW=len(sys.argv)>2
    if NEW:
        import newmap; f=[x[:2] for x in newmap.rows()]
        if sys.argv[2] in('n9','nA','nB','nC','nD'): f=[(k,'../'+p) for k,p,_,sp in json.load(open('../%s.json'%sys.argv[2])) if V<2 or sp=='tr']
        if sys.argv[2]=='n6': f=[(k,'../'+p) for k,p,_,sp in json.load(open('../n6.json')) if V<2 or sp=='tr']
        if sys.argv[2]=='n5': f=[(k,'../'+p) for k,p,_,sp in json.load(open('../n5.json')) if V<2 or sp=='tr']
        if sys.argv[2] in('pd','pq'): f=[('p/'+os.path.basename(q),'../'+q) for q,_,_ in json.load(open('../pdkeep.json' if sys.argv[2]=='pd' else '../pdnew.json'))]
    if V==9:   # scanner test: held-out items that can be cut out cleanly, placed on a scanner, whole photo
        import zlib; f=[x for x in f if (x[0].startswith('oi/') and zlib.crc32(x[0][3:].encode())%5==0) or x[0].startswith('g/test')]; f=[x for x in f if scene.cutout(Image.open(x[1]).convert('RGB')) is not None]
    elif V>1: f=[x for x in f if not x[0].startswith('g/test')]
    m=timm.create_model('tf_efficientnetv2_s.in21k',pretrained=False); m.load_state_dict(safeload.load('ev2s.pth')); m.eval()
    np.savez('head21k.npz',w=m.classifier.weight.detach().numpy(),b=m.classifier.bias.detach().numpy()); m.reset_classifier(0); m=m.to(memory_format=torch.channels_last)
    print(m.pretrained_cfg['mean'],m.pretrained_cfg['std'],len(f),flush=True); out=[]; t=time.time()
    with torch.inference_mode():
        for n,b in enumerate(DataLoader(DS(f),64,num_workers=1)):
            with torch.autocast('cpu',torch.float32,enabled=False): out.append(m(((b.float()/255-.5)/.5).contiguous(memory_format=torch.channels_last)).half())
            if n%40==0: print(n*64,round(time.time()-t),flush=True)
    SF={'pd':'p','pq':'q','n5':'5','n6':'6','n9':'9','nA':'A','nB':'B','nC':'C','nD':'D'}.get(sys.argv[2],'n') if NEW else ''; np.savez('feat%d%s.npz'%(V,SF),k=np.array([x[0] for x in f]),f=torch.cat(out).numpy())
