import re
from timm.data import ImageNetInfo
i=ImageNetInfo('imagenet21k_goog'); D=[i.index_to_description(k) for k in range(i.num_classes())]
Q={'Opo':'bottle gourd','Jicama':'yam bean, Pach','Bitter-Melon':'balsam pear','Celeriac':'celeriac','Spaghetti':'spaghetti squash','Kabocha':'buttercup squash','Chayote':'chayote','Yuca':'^cassava|manioc','Taro':'taro, |taro plant','Kohlrabi':'kohlrabi','Quince':'^quince','Longan':'longan','Tamarind':'^tamarind','Mangosteen':'mangosteen','Durian':'^durian','Okra':'okra$|okra plant','Rutabaga':'rutabaga','Fennel':'Florence fennel','Celery':'^celery$|cultivated celery','Star-Fruit':'carambola','Leek':'^leek','Cantaloupe':'cantaloup','Collards':'^collard','Tomatillo':'tomatillo','Horseradish':'^horseradish$|horseradish root','Turnip':'^turnip$','Pattypan':'pattypan','Daikon':'daikon','Cherimoya':'cherimoya','Blackberry':'^blackberry$','Nectarine':'^nectarine$','Lemon':'^lemon$','Plum':'^plum$','Lychee':'litchi','Guava':'^guava$','Persimmon':'^persimmon$','Sunchoke':'Jerusalem artichoke','Celery':'^celery$','Endive':'Belgian endive|witloof','Savoy':'savoy cabbage','Parsnip':'^parsnip'}
SYN={k:[n for n,d in enumerate(D) if re.search(v,d)] for k,v in Q.items()}
if __name__=='__main__': print({k:[D[n][:40] for n in v] for k,v in SYN.items()})
SYN={k:v for k,v in SYN.items() if v}
# every other item: base-model categories that list the item's own name
import sys; sys.path.insert(0,'src')
from items import ITEMS as _I
_S={k:re.sub(r'(?<=[^s])s$','',v[0].lower().replace('oes','o').replace('ies','y')) for k,v in _I.items()}
_S.update({'Sweet-Potato':'sweet potato','Potato':'potato','Tomato':'tomato','Regular-Tomato':'tomato','Green-Bean':'green bean','Snow-Pea':'snow pea','Red-Beet':'beet','Jalapeno':'jalapeno','Nopales':'nopal','Yellow-Onion':'onion','Aubergine':'eggplant','Acorn':'acorn squash','Butternut':'butternut squash','Carrots':'carrot','Mushroom':'mushroom','Brussels':'brussels sprout','Bok-Choy':'bok choy','Cherry':'cherry','Corn':'corn','Cilantro':'coriander','Red-Grapefruit':'grapefruit','Green-Pear':'pear','Satsumas':'mandarin'})
for k,n in _S.items():
    if k in SYN: continue
    v=[i for i,d in enumerate(D) if n in [t.strip().lower() for t in d.split(',')]]
    if v: SYN[k]=v
_bad=re.compile('ocarina|apteryx|New Zealander|linden|whisk|candy|salt|juice|sauce|pie|soup|oil|vodka|bread')
SYN={k:[i for i in v if not _bad.search(D[i])] for k,v in SYN.items() if k in _I}; SYN={k:v for k,v in SYN.items() if v}

SYN['Boniato']=SYN['Sweet-Potato']

SYN.update({'Aloe':[19581],'Chinese-Okra':[18854,18855,18856],'Fenugreek':[13325,19906],'Calabaza':[12844,12845,18830,18832],'Chinese-Eggplant':SYN['Aubergine'],'Indian-Eggplant':SYN['Aubergine']})

SYN['Indian-Bitter-Melon']=SYN['Bitter-Melon']

SYN['Ataulfo-Mango']=SYN['Mango']; SYN['Bulb-Onion']=SYN['Green-Onion']
