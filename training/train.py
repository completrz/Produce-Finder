import torch,timm,time,math,sys
from torchvision.transforms import v2
from common import *
torch.manual_seed(0); EP=int(sys.argv[1])
xt,yt,_=data('train'); xv,yv,_=data('val')
# thin out the cartons so produce dominates
ix=torch.cat([torch.where(yt!=NOT)[0],torch.where(yt==NOT)[0][::5]])
xt,yt=xt[ix],yt[ix]; print(len(xt),len(labels),flush=True)
m=timm.create_model('mobilenetv3_large_100',drop_rate=.2,drop_path_rate=.1)
m.load_state_dict(__import__('safeload').load('mnv3.pth')); m.reset_classifier(len(labels))
M=torch.tensor([.485,.456,.406]).view(3,1,1)*255; S=torch.tensor([.229,.224,.225]).view(3,1,1)*255
aug=v2.Compose([v2.RandomResizedCrop(224,(.35,1),antialias=True),v2.RandomHorizontalFlip(),v2.RandomRotation(25),v2.ColorJitter(.35,.35,.25,.03)])
head=list(m.classifier.parameters()); hid={id(p) for p in head}
opt=torch.optim.AdamW([{'params':[p for p in m.parameters() if id(p) not in hid],'lr':6e-4},{'params':head,'lr':4e-3}],weight_decay=.02)
B=48; n=len(xt)//B; base=[g['lr'] for g in opt.param_groups]
cnt=torch.bincount(yt,minlength=len(labels)).float(); w=(cnt.mean()/cnt)**.5
L=torch.nn.CrossEntropyLoss(weight=w,label_smoothing=.1)
def ev(x,y):
    m.eval()
    with torch.inference_mode(): o=torch.cat([m((b[:,:,16:240,16:240].float()-M)/S) for b in x.split(64)])
    p=y!=NOT; t=o[p].topk(3).indices; return (t[:,0]==y[p]).float().mean().item(),(t==y[p][:,None]).any(1).float().mean().item()
for e in range(EP):
    m.train(); t0=time.time()
    if e<1:  # settle batchnorm-heavy backbone gently
        pass
    P=torch.randperm(len(xt)); tot=0
    for i in range(n):
        k=(e*n+i)/(EP*n); f=min(1,(e*n+i+1)/n)*.5*(1+math.cos(math.pi*k))
        for g,b in zip(opt.param_groups,base): g['lr']=b*f
        j=P[i*B:i*B+B]; x=torch.stack([aug(z) for z in xt[j]]).float(); x=(x-M)/S
        l=L(m(x),yt[j]); opt.zero_grad(); l.backward(); opt.step(); tot+=l.item()
    print(e,round(tot/n,3),'val top1/top3 %.3f %.3f'%ev(xv,yv),round(time.time()-t0),'s',flush=True)
    torch.save(m.state_dict(),'prod.pth')
