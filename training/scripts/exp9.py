import sys; sys.argv=['x','0']
import torch,timm,safeload,numpy as np,onnx,json,onnxruntime as ort,warnings; warnings.filterwarnings('ignore')
from onnx import numpy_helper as nh, helper as oh
from head import *; import want21,feat
h=torch.load('head_sw_e_07.pth',weights_only=True); NPi=X['Not-Produce']; idx=[];col=[]
for k,v in want21.SYN.items(): idx+=v; col+=[X[k]]*len(v)
has=torch.zeros(len(K)); has[list(set(col))]=1; G_=torch.zeros(len(idx),len(K)); G_[range(len(idx)),col]=1; G_[:,has==0]=1  # unused columns are masked below; keeps log() finite
class N(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.m=timm.create_model('tf_efficientnetv2_s.in21k',pretrained=False); s.m.load_state_dict(safeload.load('ev2s.pth')); s.m.reset_classifier(0)
        s.a=torch.nn.Linear(1280,len(K)); s.c=torch.nn.Linear(1280,len(idx)); s.a.weight.data=h['W'].contiguous(); s.a.bias.data=h['b']; s.c.weight.data=torch.from_numpy(H['w'][idx]); s.c.bias.data=torch.from_numpy(H['b'][idx])
        s.register_buffer('G',G_); s.register_buffer('has',has)
    def heads(s,f):                                   # f: [2 views, 1280] -> [1, items]
        p=torch.softmax(s.a(f),1).mean(0,keepdim=True); z=s.c(f); mx=z.amax(1,keepdim=True)
        b=torch.log(torch.exp(z-mx)@s.G)+mx; b=b.mean(0,keepdim=True); b=b*s.has; b=(b-b.sum(1,keepdim=True)/s.has.sum())*s.has
        return torch.log(torch.clamp(p,min=1e-6))+.2*b
    def forward(s,x): return s.heads(s.m(x))
n=N().eval()
if __name__=='__main__':
    torch.onnx.export(n,(torch.zeros(2,3,224,224),),'f9.onnx',input_names=['x'],output_names=['y'],opset_version=18,external_data=False,dynamo=True)
    g=onnx.load('f9.onnx'); G=g.graph; new=[]; kept=[]
    for t in G.initializer:
        a=nh.to_array(t)
        if a.dtype==np.float32 and a.ndim>=2 and a.size>256 and set(np.unique(a[:1]))-{0,1}:
            s=np.abs(a).reshape(a.shape[0],-1).max(1)/127; s[s==0]=1; q=np.clip(np.round(a/s.reshape(-1,*[1]*(a.ndim-1))),-127,127).astype(np.int8)
            kept+=[nh.from_array(q,t.name+'_q'),nh.from_array(s.astype(np.float32),t.name+'_s'),nh.from_array(np.zeros(a.shape[0],np.int8),t.name+'_z')]
            new.append(oh.make_node('DequantizeLinear',[t.name+'_q',t.name+'_s',t.name+'_z'],[t.name],axis=0))
        else: kept.append(t)
    nodes=list(G.node); del G.initializer[:]; G.initializer.extend(kept); del G.node[:]; G.node.extend(new+nodes); del G.value_info[:]
    onnx.checker.check_model(g); onnx.save(g,'q9.onnx')
    import os; os.environ.update(SW='1.01',OK='8'); os.environ['NAME']='tmp'; import head9 as T
    r=[]; 
    with torch.inference_mode(): Z=torch.cat([n.heads(torch.stack([a,b])) for a,b in zip(T.T0,T.T1)])
    m=mask([x[0] for x in T.TM]); Zx=Z.clone(); Zx[:,NPi]=-99; h=T.report(Zx,'EXPORTED')
    s=torch.tensor([x[2]=='oi' and x[4]==1 and not x[3] for x in T.TM]); best=float(min(np.arange(.3,2,.05),key=lambda c:-(torch.logsumexp((Z[s]*float(c)).log_softmax(1).masked_fill(~m[s],-99),1).clamp(min=-12)).mean().item()))
    p=(Z[s]*best).softmax(1); ok=m[s].gather(1,p.argmax(1,keepdim=True))[:,0].float(); c=p.max(1).values
    for t in(.4,.5,.6,.7): print('scale',round(best,2),'sure>=',t,'share %.2f right %.3f'%((c>=t).float().mean(),ok[c>=t].mean()))
    np_=torch.tensor([x[0]=={'Not-Produce'} for x in T.TM]); print('cartons caught %.3f'%(Z[np_].argmax(1)==NPi).float().mean(),'produce called carton %.4f'%(Z[~np_].argmax(1)==NPi).float().mean())
    json.dump(dict(scale=best,test=[[k,[X[a] for a in x[0]],x[2],bool(x[3]),x[4]] for k,x in zip(T.TK,T.TM) if x[0]!={'Not-Produce'} and x[2] in('oi','g','p')]),open('meta9.json','w'))
