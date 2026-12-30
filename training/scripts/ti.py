import csv,re,json,io,os,collections,zlib,urllib.request as u,concurrent.futures as cf
from PIL import Image
H='ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title'.split(',')
R={'Sweet-Potato':r'sweet potato|yellow sweet|batatas\b|batata.doce|camote|boniato|kumaras?\b','Jicama':'jicama','Chayote':'chayote','Poblano':'poblano','Kabocha':'kabocha','Celeriac':'celeriac|celery root','Lemongrass':'lemon ?grass','Yuca':r'\byuca\b|cassava','Taro':'taro root|eddoe','Rutabaga':'rutabaga|swedes?$','Pattypan':'patty ?pan','Spaghetti':'spaghetti squash','Kohlrabi':'kohlrabi','Sunchoke':'sunchoke|jerusalem artichoke','Radicchio':'radicchio','Arugula':'arugula','Horseradish':'horseradish','Tamarind':'tamarind','Parsnip':'parsnip','Plantain':'plantains?\\b','Tomatillo':'tomatillo','Opo':r'opo squash|bottle.?gourd$|footlong squash'}
BAD=re.compile(r'soup|pie|salad|fries|roast|baked|mash|puree|cake|curry|taco|gratin|bread|chips|sauce|salsa|stuffed|pizza|risotto|pasta|karaoke|hash|casserole|flower|tree|butterfly|moth|chicken|pork|beef|gnocchi|fritter|soba|grilled|fried|ravioli|muffin|sandwich|burger|tart|slaw|juice|tea\b|cocktail|martini|swedes? in|bacalhau|frita',re.I)
T=[]; n=collections.Counter()
for r in csv.reader(open('t2/titles.csv')):
    d=dict(zip(H,r)); t=d.get('Title','')
    if BAD.search(t): continue
    for k,x in R.items():
        if re.search(x,t,re.I) and n[k]<130: T.append((d,k)); n[k]+=1; break
print(n)
def g(a):
    d,k=a; f=f"oi2/{d['ImageID']}.jpg"
    try:
        if not os.path.exists(f):
            im=Image.open(io.BytesIO(u.urlopen(f"https://s3.amazonaws.com/open-images-dataset/{d['Subset']}/{d['ImageID']}.jpg",timeout=30).read())).convert('RGB'); im.thumbnail((480,480)); im.save(f,quality=88)
        return [f,[k],d['Title'],d['License'],d['Author'],d['OriginalLandingURL']]
    except Exception as e: return None
if __name__=='__main__':
    with cf.ThreadPoolExecutor(24) as e: X=[x for x in e.map(g,T) if x]
    json.dump(X,open('t2/ti.json','w')); print(len(X),'of',len(T))
