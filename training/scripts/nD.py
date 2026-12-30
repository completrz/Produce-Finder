"""Real honeydew (the old "honeydew" photos were yellow canary melons), Ataulfo mango and bulb onion."""
import sys,json,random,glob,os,numpy as np; sys.path.insert(0,'t2'); from n9 import *; from PIL import ImageDraw
random.seed(31); np.random.seed(31); L=json.load(open('t2/fl2.json')); PD=json.load(open('t2/pdh.json')); R=[]; fl=lambda i:f'fq/{L[i][1]}.jpg'
oi=lambda p:next(iter(glob.glob(f'oi/img/{p}*.jpg')))
def add(k,f,l,sp='tr'): assert os.path.exists(f),f; R.append(['q/'+k,f,[l] if isinstance(l,str) else l,sp])
H='Honeydew-Melon'; E={98:[(155,207,53,78),(315,318,50,66),(425,328,54,68)],97:[(137,378,65,72),(212,223,43,60),(365,122,43,55),(320,256,50,62),(430,293,58,72),(115,108,45,55)],78:[(323,386,62,87)],112:[(227,243,187,222)],100:[(282,291,75,106)]}
grp=lambda i:'HB' if i in(112,114,115) else 'HA' if 95<=i<=103 else 'HC'
for i in(95,96,97,98,99,103,102,112,114,115,83,90,94,124,125,128): add(f'{grp(i)}_{i}',fl(i),H)
im=Image.open(fl(78)); w,h=im.size; im.crop((int(w*.5),int(h*.55),w,h)).save('nd/78.jpg'); add('HC_78',f'nd/78.jpg',H)
C={'HA':[],'HB':[],'HC':[]}
for i,es in E.items():
    im=Image.open(fl(i)).convert('RGB'); w,h=im.size
    for j,(x,y,a,b) in enumerate(es):
        x,a=x*w/480,a*w/480*.96; y,b=y*h/480,b*h/480*.96; k=1.2; z=im.crop((int(max(0,x-a*k)),int(max(0,y-b*k)),int(min(w,x+a*k)),int(min(h,y+b*k)))); z.save(f'nd/{i}_{j}.jpg',quality=92); add(f'{grp(i)}_{i}_{j}',f'nd/{i}_{j}.jpg',H)
        m=Image.new('L',im.size); ImageDraw.Draw(m).ellipse((x-a,y-b,x+a,y+b),fill=255); m=m.filter(ImageFilter.GaussianBlur(1.2)); bx=m.getbbox(); s=300/max(bx[2]-bx[0],bx[3]-bx[1]); q=[v.crop(bx) for v in(im,m)]; q=[v.resize((int(v.width*s),int(v.height*s)),Image.LANCZOS) for v in q] if s>1 else q; C[grp(i)].append(tuple(q))
for g,n in(('HA',45),('HB',15),('HC',20)):
    for i in range(n): f=f'syn9/hd_{g}_{i}.jpg'; comp(C[g],i,f); add(f'{g}_s{i}',f,H)
add('HT_wk','mt/wk_Honeydew.jpg',H,'te')
A='Ataulfo-Mango'; te={'04d761326','0797dd943','21c16b52b','f117db239','377a6b0fa'}
AO='11d0d49a5 1d475085e 35218291a 377a6b0fa 5979bfdc6 74281e7df dbe13f114 eaecff487 ef8f48f7b f117db239 f40c27c72 04d761326 0797dd943 21c16b52b'.split()
for p in AO: f=oi(p); add('AO_'+p,f,A,'te' if p in te else 'tr')
add('AO_23',fl(23),A)
for i in(3,16,38,80,85,92,101,107,108,128,167,177,186,193,220,222,233,250,263,272,58,62,120): add(f'AP_{i}',PD[i][0],A,'te' if i in(85,92,222,250,272) else 'tr')
for i in(12,25,37,52,94,95,140,183,208,215,223,256,260,270,34,36,55,61,68,115,130,141,172): add(f'MP_{i}',PD[i][0],'Mango')
B='Bulb-Onion'; BO='338ef7c1484 49b0104f5c1 864653615f9 70da40cb5a3 fb378c86342 8f05c0cc67c cb1904dfe62'.split()
for p in BO: add('BO_'+p,oi(p),B,'te' if p in('49b0104f5c1','70da40cb5a3') else 'tr')
for i in(209,210,211,258): add(f'BO_{i}',fl(i),B,'te' if i==258 else 'tr')
im=Image.open(fl(211)); w,h=im.size
for j,b in enumerate(((.25,0,.8,.75),(.35,.25,1,1),(0,.1,.6,.9))): im.crop((int(b[0]*w),int(b[1]*h),int(b[2]*w),int(b[3]*h))).save(f'nd/211_{j}.jpg'); add(f'BO_211_{j}',f'nd/211_{j}.jpg',B)
c=cut('mt/bulb_onion.png',thr=28); q=tuple(v.resize((v.width*2,v.height*2),Image.LANCZOS) for v in c)
for i in range(45): f=f'syn9/bu_{i}.jpg'; comp([q],i,f); add(f'BH_{i}',f,B)
for i in(134,180,210,241,228): add(f'GP_{i}',PD[i][0],'Green-Onion')
CUT='0fd7eb400 11747b789 2b31de918 36c93ef74 3a753b0fb 5c0f50a84 64917ae04 7ad86187e 7b19bae57 81657a4dd 908a88a93 915fa1b50 a5adc35ce a66e14239 abb5f1107 af5bcc443 b37654407 b5f6975da bced4f141 bf51df396 c5a3a8dfd c60097588 ce840311b d3ed451ae e94e408f1 311a69ffa 36f19d05e 7c1abc7a9 7fa6bc14b e61885079'.split()
b=lambda p:os.path.basename(oi(p))[:-4]
if __name__=='__main__':
    json.dump(R,open('nD.json','w')); json.dump(dict(drop=[b(p) for p in AO+BO+['35a1c87ed','2ef9731e2']],both=[b(p) for p in CUT]),open('nD_re.json','w'))
    import collections; print(len(R),collections.Counter((r[2][0],r[3]) for r in R)); S=[r for r in R if '_s' not in r[0] or r[0].endswith('0')]; S=[r for r in S if 'BH' not in r[0] or r[0].endswith('0')]; sheet([r[1] for r in S],'t2/nD.png',15,120,[r[0][2:] for r in S])
