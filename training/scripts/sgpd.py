# keep a found photo only if it looks more like raw produce of that kind than like a dish, plant, drawing or another item
import sys,json,os,torch,collections
sys.path.insert(0,'../src'); from items import ITEMS; import sg
EX={'Malanga':'malanga root','Mamey':'mamey sapote','Anaheim':'anaheim pepper','Honeycrisp':'honeycrisp apple','Fuji':'fuji apple','Envy':'envy apple','Cosmic-Crisp':'cosmic crisp apple','Calabaza':'calabaza squash'}
R=[(f,k,c) for f,k,c,l in json.load(open('pdgot.json'))]+([(x['f'],[x['k']],x['t']) for x in json.load(open('cm.json'))] if os.path.exists('cm.json') else [])
nm={k:v[0].lower() for k,v in ITEMS.items()}|EX; ks=sorted(nm)
G=['a photo of fresh raw whole {} at a grocery store','a photo of a raw {} on a table']; Bd=['a cooked dish on a plate','a salad in a bowl','a plant growing in a garden','a tree with leaves','flowers','a drawing or illustration','a logo or text','a person','a jar or package of food','chopped food in a pan','an animal','a landscape']
T=sg.text([g.format(nm[k]) for k in ks for g in G]+Bd); print(len(R),flush=True); S=sg.emb([r[0] for r in R],1).float()@T.T
g=S[:,:2*len(ks)].reshape(len(R),len(ks),2).mean(2); b=S[:,2*len(ks):].max(1).values; top=g.topk(4).indices; keep=[]
for i,(f,k,c) in enumerate(R):
    a=[x for x in k if g[i,ks.index(x)]>b[i] and ks.index(x) in top[i]]
    if a: keep.append((f,a,round((g[i,ks.index(a[0])]-b[i]).item(),4)))
torch.save(dict(R=R,ks=ks,g=g,b=b),'sgpd.pt'); json.dump(keep,open('pdkeep.json','w')); c=collections.Counter(x for _,a,_ in keep for x in a); print('done kept',len(keep),dict(c))
