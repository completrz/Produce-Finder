"""Reference pictures: one per item, and one per variety where they look different."""
import json,csv,os,re,sys,shutil; from PIL import Image; import numpy as np
S='/tmp/claude-0/s/348907708340/scratchpad/'; R='/home/user/produce-finder-repo/training/'; sys.path.insert(0,'/home/user/produce-finder-repo/src'); from items import ITEMS,shown
G=json.load(open(S+'t2/rk.json')); H2=json.load(open(S+'t2/rk2.json')); W=json.load(open(S+'t2/wk.json')) if os.path.exists(S+'t2/wk.json') else {}
Hd='ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title'.split(',')
M={r[0]:dict(zip(Hd,r)) for f in('t2/oimeta_all.csv','t2/titles3.csv') for r in csv.reader(open(S+f))}
g=lambda i:G[i][0]; h=lambda i:H2[i][0]; w=lambda n,alt=None:('wk',n) if n in W and os.path.exists(S+W[n]['file']) else alt; u=lambda n:f'heb/{n}.png'
ONE={'Asian-Pear':g(1185),'Taro':u('taro'),'Serrano':u('serrano'),'Persimmon':u('persimmon'),'Honeydew-Melon':'oi/x/813b9f37139ae66f.jpg','Ataulfo-Mango':u('ataulfo'),'Bulb-Onion':u('bulb_onion'),'White-Onion':u('white_onion'),'Sweet-Onion':u('sweet_onion'),'Yellow-Squash':g(1613),'Poblano':g(1356),'Prickly-Pear':g(1173),'Rutabaga':w('Swede - rutabaga - veggiegroup.jpg',g(1422)),
'Kabocha':'oi/x/dc5cc69576586588.jpg','Pomelo':g(1345),'Tamarind':g(1591),'Red-Leaf':h(176),'Endive':g(1260),'Lemongrass':g(1257),'Pearl-Onion':w('Pearl onions.jpg',g(242)),'Horseradish':w('Kren Verkauf.jpg',g(1191))}
for a,b in dict(aloe='Aloe',anaheim='Anaheim',bitter_melon='Bitter-Melon',calabaza='Calabaza',chayote='Chayote',chinese_eggplant='Chinese-Eggplant',chinese_okra='Chinese-Okra',fenugreek='Fenugreek',indian_bitter_melon='Indian-Bitter-Melon',indian_eggplant='Indian-Eggplant',jicama='Jicama',napa='Napa',navel_orange='Orange',okra='Okra',plantain='Plantain',rhubarb='Rhubarb',sugarcane='Sugarcane',turnip='Turnip').items(): ONE[b]=u(a)
KIND={'Watermelon':{'Seeded':g(366),'Seedless':g(373)},'Plum':{'Black':u('black_plum'),'Red':g(1513)},'Satsumas':{'Clementine':g(1275),'Satsuma':g(1403)},
'Carrots':{'Loose':g(1022),'Bunch':g(1295)},'Cucumber':{'Regular':g(496),'English':h(413)},'Potato':{'Russet':u('russet'),'White':h(922),'Yellow':h(889)},'Red-Beet':{'Loose':g(1745),'Bunch':g(1840)},
'Green-Pear':{'Bartlett':w('BARTLETT',g(565)),'Anjou':w('ANJOU',g(542))},'Parsley':{'Curly':g(614),'Italian':g(1193)},'Broccoli':{'':'=','Florettes':g(662)},
'Grape':{'Green':u('white_grapes'),'Red':u('red_grapes')},'Snow-Pea':{'Snow':g(1756),'Snap':g(793)},'Corn':{'Yellow':g(888),'White':g(1638)},
'Bok-Choy':{'Regular':u('bok_choy'),'Baby':u('baby_bok_choy')},'Lettuce':{'Iceberg':h(162),'Green leaf':h(8) if 0 else g(932)}}
BOX={'oi/x/813b9f37139ae66f.jpg':(.5,.6,.83,1),'oi/x/dc5cc69576586588.jpg':(0,.42,1,1),g(1257):(0,.38,1,1),g(1191):(.05,.15,.95,.9),g(1613):(0,0,.95,1)}   # keeps the produce, leaves out price cards and marks
def save(src,out):
    f=W[src[1]]['file'] if isinstance(src,tuple) else src; im=Image.open(S+f)
    if f.startswith('heb/'):
        im=im.convert('RGBA'); b=Image.new('RGBA',im.size,'white'); b.alpha_composite(im); im=b.convert('RGB'); a=np.asarray(im).min(2)<235; y=np.where(a.any(1))[0]; x=np.where(a.any(0))[0]; im=im.crop((x[0],y[0],x[-1]+1,y[-1]+1))
        if im.height>5*im.width: im=im.crop((0,int(im.height*.3),im.width,int(im.height*.3)+int(im.width*6)))
        k=int(max(im.size)*1.06); c=Image.new('RGB',(k,k),'white'); c.paste(im,((k-im.width)//2,(k-im.height)//2)); im=c
    else:
        im=im.convert('RGB')
        if src in BOX: a,b,c,d=BOX[src]; im=im.crop((int(a*im.width),int(b*im.height),int(c*im.width),int(d*im.height)))
        k=min(im.size); im=im.crop(((im.width-k)//2,(im.height-k)//2,(im.width+k)//2,(im.height+k)//2))
    im.resize((320,320),Image.LANCZOS).save(out,quality=88)
def credit(name,src):
    if isinstance(src,tuple): d=W[src[1]]; return None if d['license'].lower().startswith(('public','cc0')) else f"{name}: \"{src[1].rsplit('.',1)[0]}\" by {d['author'].strip()}, {d['license']}{' ('+d['lurl'].replace('https://','')+')' if d['lurl'] else ''}, cropped. {d['page'].replace('https://','')}"
    d=M.get(os.path.basename(src)[:-4]); return None if not src.startswith('oi/') else f"{name}: \"{d['Title'].strip()}\" by {d['Author'].strip()}, CC BY 2.0 (creativecommons.org/licenses/by/2.0), cropped. {d['OriginalLandingURL'].replace('https://www.','')}"
if __name__=='__main__':
    old=json.load(open(S+'refs.json')); oc=json.load(open(S+'credits.json')); P=R+'pictures/'; refs=[];kinds={};cr=[];miss=[]
    for k in ITEMS:
        n=ITEMS[k][0]
        if k in KIND:
            assert [c[0] for c in shown(k)]==list(KIND[k]),k; kinds[k]={}
            for l,src in KIND[k].items():
                if src is None: miss.append(f'{n} / {l}'); continue
                if src=='=': kinds[k][l]=k+'.jpg'; cr+=[credit(n,old[k])] if k in oc else []; continue
                f=f"{k}--{(l or 'whole').replace(' ','-')}.jpg"; save(src,P+f); kinds[k][l]=f; cr.append(credit(f'{n}, {l.lower()}',src))
            refs.append(next(iter(kinds[k].values()),None)); continue
        if ONE.get(k): save(ONE[k],P+k+'.jpg'); cr.append(credit(n,ONE[k])); refs.append(k+'.jpg')
        elif os.path.exists(P+k+'.jpg'): refs.append(k+'.jpg'); cr.append(f"{n}: \"{oc[k]['Title'].strip()}\" by {oc[k]['Author'].strip()}, CC BY 2.0 (creativecommons.org/licenses/by/2.0), cropped. {oc[k]['OriginalLandingURL'].replace('https://www.','')}" if k in oc else None)
        else: refs.append(None); miss.append(n)
    m=json.load(open(S+'w/meta9.json')); L=list(ITEMS)
    top=['Aloe, bitter melon, Chinese okra, eggplant, grape and other pictures on a plain white background: H-E-B product photos.','Store photos: Grocery Store Dataset by Marcus Klasson, MIT License. Most other photos: public domain, from the PD12M collection.','Opo squash: Vegetable Image Dataset by Ahmed, Mamun and Asif, CC BY-SA 4.0 (creativecommons.org/licenses/by-sa/4.0), cropped.']
    json.dump(dict(labels=L+['Not-Produce'],scale=m['scale'],sure=.6,refs=refs,kinds=kinds,credits=top+[c for c in dict.fromkeys(cr) if c]),open(R+'meta.json','w'),indent=1,ensure_ascii=False)
    shutil.copy(S+'w/q9.onnx',R+'q.onnx'); json.dump(m['test'],open(S+'w/test9.json','w')); used={x for x in refs if x}|{f for v in kinds.values() for f in v.values()}
    print('missing',miss); print('unused',[f for f in os.listdir(P) if f not in used and not f.startswith('test-')])
