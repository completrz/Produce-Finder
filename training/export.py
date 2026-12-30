# compress to 8-bit weights, check on held-out test photos, pick reference/sample pictures
import torch,timm,numpy as np,onnx,json,onnxruntime as ort,random,warnings; warnings.filterwarnings('ignore')
from onnx import numpy_helper as nh, helper as oh
from common import *
m=timm.create_model('mobilenetv3_large_100',num_classes=len(labels)); m.load_state_dict(torch.load('prod.pth',weights_only=True)); m.eval()
torch.onnx.export(m,(torch.zeros(1,3,224,224),),'f.onnx',input_names=['x'],output_names=['y'],opset_version=18,external_data=False,dynamo=True)
g=onnx.load('f.onnx'); G=g.graph; new=[]; kept=[]
for t in G.initializer:
    a=nh.to_array(t)
    if a.dtype==np.float32 and a.ndim>=2 and a.size>256:
        s=np.abs(a).reshape(a.shape[0],-1).max(1)/127; s[s==0]=1; q=np.clip(np.round(a/s.reshape(-1,*[1]*(a.ndim-1))),-127,127).astype(np.int8)
        kept+=[nh.from_array(q,t.name+'_q'),nh.from_array(s.astype(np.float32),t.name+'_s'),nh.from_array(np.zeros(a.shape[0],np.int8),t.name+'_z')]
        new.append(oh.make_node('DequantizeLinear',[t.name+'_q',t.name+'_s',t.name+'_z'],[t.name],axis=0))
    else: kept.append(t)
nodes=list(G.node); del G.initializer[:]; G.initializer.extend(kept); del G.node[:]; G.node.extend(new+nodes); del G.value_info[:]
onnx.checker.check_model(g); onnx.save(g,'q.onnx')
S=ort.InferenceSession('q.onnx')
M=np.array([.485,.456,.406],np.float32).reshape(3,1,1)*255; D_=np.array([.229,.224,.225],np.float32).reshape(3,1,1)*255
def run(X): return np.concatenate([S.run(None,{'x':((x[:,16:240,16:240].numpy()-M)/D_)[None]})[0] for x in X])
X,y,P=data('test'); y=y.numpy(); Z=run(X); p=y!=NOT
def acc(Z,y,k): 
    Z=Z.copy(); Z[:,NOT]=-99; return (np.argsort(-Z,1)[:,:k]==y[:,None]).any(1)
a1,a3=acc(Z[p],y[p],1),acc(Z[p],y[p],3)
print('produce test n',p.sum(),'top1 %.3f top3 %.3f'%(a1.mean(),a3.mean()),'produce called not-produce %.3f'%(Z[p].argmax(1)==NOT).mean(),'cartons caught %.3f'%(Z[~p].argmax(1)==NOT).mean())
yy=y[p]; rows=[(labels[c],int((yy==c).sum()),a1[yy==c].mean(),a3[yy==c].mean()) for c in range(NOT)]
print('macro top1 %.3f top3 %.3f'%(np.mean([r[2] for r in rows]),np.mean([r[3] for r in rows])))
for r in sorted(rows,key=lambda r:r[3])[:14]: print('  %s n=%d top1 %.2f top3 %.2f'%r)
# temperature on val photos, so "not sure" means something
Xv,yv,_=data('val'); Zv=torch.tensor(run(Xv)); sc=min(np.arange(.5,3,.1),key=lambda s:torch.nn.functional.cross_entropy(Zv*float(s),yv).item())
pr=torch.softmax(torch.tensor(Z[p])*float(sc),1).numpy(); c=pr.max(1)
for t in(.5,.6,.7,.8): print('sure>=%.1f share %.2f right %.3f'%(t,(c>=t).mean(),a1[c>=t].mean()),'| unsure top1 %.2f top3 %.2f'%(a1[c<t].mean(),a3[c<t].mean()))
Xt,yt,Pt=data('train'); Zt=torch.softmax(torch.tensor(run(Xt)),1).numpy(); yt=yt.numpy()
refs=[Pt[max(np.where(yt==c)[0],key=lambda i:Zt[i,c])] for c in range(NOT)]
random.seed(4); T=[P[i] for i in np.where(p)[0]]; samples=random.sample(T,10)
json.dump(dict(labels=labels,scale=float(sc),n=int(p.sum()),top1=float(a1.mean()),top3=float(a3.mean()),refs=refs,samples=samples,per=rows,test=[[q,int(c)] for q,c in zip(P,y)]),open('meta.json','w'),default=float)
