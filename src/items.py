"""Everything the camera can name: key -> (name, IFPS commodity, codes, tip). Codes are checked against the PLU list by check()."""
S=lambda a,b:[['Small',a],['Large',b]]
O=lambda a:[['',a]]
from codes import ITEMS as OLD
ITEMS={k:v for k,v in OLD.items() if k not in('Anjou','Conference')}
P='PEPPERS (CAPSICUMS)'; SQ='SQUASH'; L='LETTUCE'
ITEMS.update({
'Green-Pear':('Green pear','PEARS',[['Bartlett','4409'],['Anjou','4416']],'Large'),'Asian-Pear':('Asian pear','PEARS',O('4408'),'Brown'),
'McIntosh':('McIntosh apple','APPLES',S('4152','4154')),
'Opo':('Opo squash',SQ,O('3141')),'Yuca':('Yuca','YUCA ROOT/CASSAVA/MANIOC',O('4819')),'Taro':('Taro','TARO ROOT (DASHEEN)',O('4794')),'Jicama':('Jicama','JICAMA/YAM BEAN',O('4626')),
'Chayote':('Chayote','SQUASH',O('4761')),'Bitter-Melon':('Bitter melon','BITTER MELON/BITTER GOURD, Foo Qua',O('4783')),'Celeriac':('Celery root','CELERY ROOT/CELERIAC',O('4585')),
'Cilantro':('Cilantro','CILANTRO (CHINESE PARSLEY/CORIANDER)',O('4889')),'Parsley':('Parsley','PARSLEY',[['Curly','4899'],['Italian','4901']]),
'Jalapeno':('Jalapeno','PEPPERS (CAPSICUMS)',O('4693'),'Green'),'Serrano':('Serrano pepper',P,O('4709')),'Habanero':('Habanero',P,O('3125')),'Poblano':('Poblano pepper',P,O('4705')),
'White-Onion':('White onion','ONIONS',O('4663')),'Sweet-Onion':('Sweet onion','ONIONS',O('4166')),
'Okra':('Okra','OKRA',O('4655')),'Daikon':('Daikon','DAIKON',O('4598')),'Tomatillo':('Tomatillo','TOMATOES',O('4801')),'Nopales':('Nopales','CACTUS LEAVES (Nopales/Cactus Pads)',O('4558')),
'Prickly-Pear':('Prickly pear','CACTUS PEAR (PRICKLY PEAR)',O('4255')),'Kale':('Kale','KALE',O('4627')),'Collards':('Collard greens','GREENS',O('4614')),'Plantain':('Plantain','BANANAS',O('4235')),
'Persimmon':('Persimmon','PERSIMMON',O('4428')),'Dragon-Fruit':('Dragon fruit','PITAHAYA',O('3040')),'Celery':('Celery','CELERY',O('4070')),'Broccoli':('Broccoli','BROCCOLI',[['','4060'],['Florettes','4548']]),
'Cauliflower':('Cauliflower','CAULIFLOWER',O('4079')),'Radish':('Radish','RADISH',O('4089'),'Bunch, red'),'Turnip':('Turnip','TURNIP',O('4811')),'Rutabaga':('Rutabaga','RUTABAGAS (SWEDE)',O('4747')),
'Artichoke':('Artichoke','ARTICHOKES',O('4762')),'Fennel':('Fennel','FENNEL',O('4515')),'Lychee':('Lychee','LYCHEES',O('4309')),'Guava':('Guava','GUAVA',O('4299')),
'Butternut':('Butternut squash',SQ,O('4759')),'Acorn':('Acorn squash',SQ,O('4750')),'Spaghetti':('Spaghetti squash',SQ,O('4776')),'Kabocha':('Kabocha',SQ,O('4769')),'Pattypan':('Pattypan squash',SQ,O('4773')),'Yellow-Squash':('Yellow squash',SQ,O('4782')),
'Pumpkin':('Pumpkin','PUMPKIN',O('4735')),'Pomelo':('Pomelo','GRAPEFRUIT',O('4279')),'Kumquat':('Kumquat','KUMQUAT',O('4303')),'Cherimoya':('Cherimoya','CHERIMOYA',O('4257')),'Star-Fruit':('Star fruit','CARAMBOLA (STARFRUIT)',O('4256')),
'Grape':('Grapes','GRAPES',[['Green','4022'],['Red','4023']],'Seedless'),'Strawberry':('Strawberries','BERRIES',[['Pint','4028'],['Quart','4248']]),'Blueberry':('Blueberries','BERRIES',O('4240')),'Raspberry':('Raspberries','BERRIES',O('4054')),'Blackberry':('Blackberries','BERRIES',O('4239')),
'Cherry':('Cherries','CHERRIES',O('4045')),'Fig':('Figs','FIGS',O('4266')),'Apricot':('Apricot','APRICOTS',S('4218','3302')),'Coconut':('Coconut','COCONUTS',O('4261')),'Jackfruit':('Jackfruit','JACKFRUIT',[['Green','3454'],['Yellow','3455']]),'Rambutan':('Rambutan','RAMBUTAN',O('3041')),
'Quince':('Quince','QUINCE',O('4447')),'Durian':('Durian','',[]),'Mangosteen':('Mangosteen','MANGOSTEEN',O('3042')),'Longan':('Longan','LONGAN',O('4307')),'Tamarind':('Tamarind','TAMARIND',O('4448')),
'Green-Bean':('Green beans','BEANS',O('4066')),'Snow-Pea':('Snow or snap peas','PEAS',[['Snow','4092'],['Snap','4675']]),'Corn':('Corn','CORN',[['Yellow','4078'],['White','4077']]),'Brussels':('Brussels sprouts','BRUSSELS SPROUTS',O('4550')),
'Red-Cabbage':('Red cabbage','CABBAGE',O('4554')),'Savoy':('Savoy cabbage','CABBAGE',O('4555')),'Napa':('Napa cabbage','CABBAGE',O('4552')),'Bok-Choy':('Bok choy','BOK CHOY (PAK CHOI)',O('4545')),
'Lettuce':('Lettuce',L,[['Iceberg','4061'],['Green leaf','4076']]),'Romaine':('Romaine',L,O('4640')),'Red-Leaf':('Red leaf lettuce',L,O('4075')),'Spinach':('Spinach','SPINACH',O('4090')),'Chard':('Chard','CHARD (SWISS CHARD)/SILVERBEET',O('4586')),
'Arugula':('Arugula','ARUGULA/ROCKET',O('4884')),'Radicchio':('Radicchio','RADICCHIO',O('4738')),'Endive':('Belgian endive','BELGIAN ENDIVE (WITLOOF CHICORY)',O('4543')),
'Basil':('Basil','BASIL',O('4885')),'Mint':('Mint','MINT',O('4896')),'Dill':('Dill','DILL',O('4891')),'Rosemary':('Rosemary','ROSEMARY',O('4903')),'Lemongrass':('Lemongrass','LEMONGRASS',O('4894')),
'Parsnip':('Parsnip','PARSNIP',O('4672')),'Red-Onion':('Red onion','ONIONS',O('4082')),'Shallot':('Shallot','ONIONS',O('4662')),'Pearl-Onion':('Pearl onion','ONIONS',O('4660')),'Green-Onion':('Green onion','ONIONS',O('4068')),
'Roma':('Roma tomato','TOMATOES',O('4087')),'Cherry-Tomato':('Cherry tomato','TOMATOES',O('4796')),'Mushroom':('White mushroom','MUSHROOMS',O('4085')),'Shiitake':('Shiitake','MUSHROOMS',O('4651')),'Oyster-Mushroom':('Oyster mushroom','MUSHROOMS',O('4649')),
'Kohlrabi':('Kohlrabi','KOHLRABI',O('4628')),'Horseradish':('Horseradish','HORSERADISH ROOT',O('4625')),'Turmeric':('Turmeric','',[]),'Sunchoke':('Sunchoke','SUNCHOKES (JERUSALEM ARTICHOKES)',O('4791')),
'Rhubarb':('Rhubarb','RHUBARB',O('4745')),'Sugarcane':('Sugar cane','SUGAR CANE',O('4790'))})
ITEMS['Sweet-Potato']=('Sweet potato','SWEET POTATO/YAM/KUMARA',O('4816'),'Orange inside')
ITEMS['Boniato']=('Boniato','BONIATO',O('4546'),'Purple-red skin, white inside')
ITEMS['Bok-Choy']=('Bok choy','BOK CHOY (PAK CHOI)',[['Regular','4545'],['Baby','4544']])
ITEMS.update({'Anaheim':('Anaheim pepper','PEPPERS (CAPSICUMS)',O('4677')),'Aloe':('Aloe vera leaf','ALOE VERA LEAVES',O('3064')),'Chinese-Okra':('Chinese okra','OKRA',O('4656'),'Luffa, long with ridges'),
'Calabaza':('Calabaza squash','SQUASH',O('4760'),'Lighter than zucchini'),'Chinese-Eggplant':('Chinese eggplant','EGGPLANT (AUBERGINE)',O('3089'),'Long and thin'),'Indian-Eggplant':('Indian eggplant','EGGPLANT (AUBERGINE)',[],'Small and round'),'Fenugreek':('Fenugreek (methi)','',[])})
ITEMS['Bitter-Melon']=('Bitter melon','BITTER MELON/BITTER GOURD, Foo Qua',O('4783'),'Smooth, rounded bumps')
ITEMS['Indian-Bitter-Melon']=('Indian bitter melon','BITTER MELON/BITTER GOURD, Foo Qua',[],'Spiky bumps')
ITEMS['Honeydew-Melon']=('Honeydew','MELON',O('4034'),'Pale and smooth')
ITEMS['Ataulfo-Mango']=('Ataulfo mango','MANGO',S('4312','4961'),'Yellow, also called honey mango')
ITEMS['Bulb-Onion']=('Bulb onion','ONIONS',O('4659'),'Green tops, round white bulbs')
# Look-alikes: when one is among the matches, the other is listed right after it
PAIRS=[['Cantaloupe','Honeydew-Melon'],['Yellow-Onion','Sweet-Onion'],['White-Onion','Sweet-Onion']]
# Items the model knows that H-E-B does not sell under their own code: a match counts for the second one, and the first is not listed
MERGE={'Regular-Tomato':'Beef-Tomato'}
# Codes shown on H-E-B's own product pages where they differ from the published list: key -> [label, H-E-B code, published code or '']
STORE={'Bulb-Onion':[['','3211','4659']],'Bok-Choy':[['Regular','4874','4545']],'Chinese-Eggplant':[['','6077','3089']],'Grape':[['Green','3343','4022'],['Red','3344','4023']],
'Indian-Eggplant':[['','7175','']],'Fenugreek':[['','6855','']],'Sugarcane':[['Barcode','4122053233','4790']],'Indian-Bitter-Melon':[['','3215','4783']]}
SHOWN={'Bok-Choy':[['Baby','4544']]}
# Groups on the home screen, in this order. Every listed item is in exactly one.
CATS={k:v.split() for k,v in {
'Apples and pears':'Golden-Delicious Granny-Smith Pink-Lady Red-Delicious Royal-Gala McIntosh Kaiser Green-Pear Asian-Pear Quince',
'Berries and grapes':'Strawberry Blueberry Raspberry Blackberry Cherry Grape',
'Citrus':'Orange Satsumas Lemon Lime Red-Grapefruit Pomelo Kumquat',
'Melons':'Cantaloupe Galia-Melon Honeydew-Melon Watermelon',
'Peaches and plums':'Peach Nectarine Plum Apricot',
'Tropical and other fruit':'Banana Plantain Avocado Mango Ataulfo-Mango Pineapple Papaya Kiwi Coconut Guava Dragon-Fruit Star-Fruit Passion-Fruit Prickly-Pear Pomegranate Persimmon Fig Lychee Longan Rambutan Mangosteen Cherimoya Durian Jackfruit Tamarind',
'Tomatoes':'Beef-Tomato Vine-Tomato Roma Cherry-Tomato Tomatillo',
'Peppers':'Green-Bell-Pepper Orange-Bell-Pepper Red-Bell-Pepper Yellow-Bell-Pepper Jalapeno Serrano Habanero Poblano Anaheim',
'Squash':'Zucchini Yellow-Squash Pattypan Butternut Acorn Spaghetti Kabocha Calabaza Pumpkin Chayote Opo Chinese-Okra Bitter-Melon Indian-Bitter-Melon',
'Onions and garlic':'Yellow-Onion White-Onion Sweet-Onion Red-Onion Bulb-Onion Green-Onion Pearl-Onion Shallot Leek Garlic',
'Potatoes and roots':'Potato Sweet-Potato Boniato Yuca Taro Jicama Carrots Parsnip Red-Beet Radish Daikon Turnip Rutabaga Celeriac Ginger Turmeric Horseradish Sunchoke',
'Lettuce and greens':'Lettuce Romaine Red-Leaf Spinach Arugula Kale Collards Chard Endive Radicchio',
'Cabbage and broccoli':'Cabbage Red-Cabbage Savoy Napa Bok-Choy Brussels Broccoli Cauliflower Kohlrabi',
'Herbs':'Cilantro Parsley Basil Mint Dill Rosemary Lemongrass Fenugreek',
'Mushrooms':'Mushroom Brown-Cap-Mushroom Shiitake Oyster-Mushroom',
'More vegetables':'Asparagus Artichoke Celery Corn Cucumber Aubergine Chinese-Eggplant Indian-Eggplant Green-Bean Snow-Pea Okra Fennel Rhubarb Nopales Aloe Sugarcane'}.items()}
def shown(k):
    """Codes for the page: H-E-B's where known. The third value is the published code, used for organic."""
    s=STORE.get(k); o=SHOWN.get(k,[])
    return ITEMS[k][2] if not s else s+o
def with_store(T):
    """Search rows: adds H-E-B's codes, drops other produce that has the same number, and notes the replaced published codes."""
    new=[[c,ITEMS[k][0]+(', '+l if l and l!='Barcode' else ''),'H-E-B barcode' if l=='Barcode' else 'H-E-B code',ITEMS[k][1],p] for k,v in STORE.items() for l,c,p in v]
    new.append(['4577','Celery','in the H-E-B app','CELERY',''])
    mine={r[0] for r in new}; out=[]
    for t in T:
        if t[0] in mine: continue
        r=next((c for k,v in STORE.items() for l,c,p in v if p==t[0] and k!='Indian-Bitter-Melon' and t[3]==ITEMS[k][1]),None)
        out.append(t if not r else [t[0],t[1],', '.join(x for x in (t[2],'standard code, H-E-B uses '+r) if x),t[3]])
    return new+out
def check(T):
    """Every code must exist under its commodity, and its size or variety label must appear in the published entry."""
    by={}; bad=[]
    for t in T: by.setdefault((t[0],t[3]),[]).append((t[1]+' '+t[2]).lower())
    ALT={'TX small':'small, grown in tx','TX large':'large, grown in tx','Seeded':'watermelon - red','English':'english','Regular':'','Loose':'loose','Field':'field'}
    for v in ITEMS.values():
        for l,c in v[2]:
            e=' '.join(by.get((c,v[1]),[])); w=ALT.get(l,l).lower()
            if not e or w not in e or (l=='Large' and 'small' in e) or (l=='Small' and 'large' in e): bad.append((v[0],l,c,e))
    at=[k for v in CATS.values() for k in v]; bad+=[('group',k) for k in set(at)^(set(ITEMS)-set(MERGE))]+[('twice',k) for k in at if at.count(k)>1]
    return bad
if __name__=='__main__':
    import sys; from codes import table
    print(len(ITEMS),'items, problems:',check(table(sys.argv[1])))
