import torch,glob,os,time,sys,numpy as np
from PIL import Image; from transformers import AutoModel,AutoTokenizer; from torch.utils.data import Dataset,DataLoader
m=AutoModel.from_pretrained('sig').eval()
class D(Dataset):
    def __init__(s,f): s.f=f
    def __len__(s): return len(s.f)
    def __getitem__(s,i):
        try: im=Image.open(s.f[i]).convert('RGB')
        except Exception: im=Image.new('RGB',(9,9))
        return torch.from_numpy(np.asarray(im.resize((224,224),Image.BILINEAR)).copy()).permute(2,0,1)
def vec(o): return o if torch.is_tensor(o) else o.pooler_output
def emb(f,log=0):
    o=[];t=time.time()
    with torch.inference_mode():
        for n,b in enumerate(DataLoader(D(f),32,num_workers=1)):
            o.append(torch.nn.functional.normalize(vec(m.get_image_features(pixel_values=b.float()/127.5-1)),dim=1).half())
            if log and n%20==0: print(n*32,round(time.time()-t),flush=True)
    return torch.cat(o)
tk=None
def text(p):
    global tk; tk=tk or AutoTokenizer.from_pretrained('sig')
    x=tk([q.lower() for q in p],padding='max_length',max_length=64,truncation=True,return_tensors='pt')
    with torch.inference_mode(): return torch.nn.functional.normalize(vec(m.get_text_features(input_ids=x['input_ids'])),dim=1)
if __name__=='__main__':
    f=sorted(glob.glob('f262/*.jpg'))+sorted(glob.glob('oi/img/*.jpg')); print(len(f),flush=True); torch.save((f,emb(f,1)),'sg.pt'); print('done')
