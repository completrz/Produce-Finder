import glob,os,zlib,collections
from head import A
P=''
B=lambda s:set(A[s].split())
F={'avocado':'Avocado','apricot':'Apricot','banana':'Banana','bell_pepper':B('Bell pepper'),'bitter_gourd':'Bitter-Melon','black_berry':'Blackberry','blueberry':'Blueberry','bottle_gourd':'Opo','cantaloupe':'Cantaloupe','muskmelon':'Cantaloupe','carambola':'Star-Fruit','cherimoya':'Cherimoya','cherry':'Cherry','clementine':'Satsumas','mandarine':'Satsumas','satsuma':'Satsumas','coconut':'Coconut','dragonfruit':'Dragon-Fruit','dragon_fruit':'Dragon-Fruit','durian':'Durian','eggplant':'Aubergine','fig':'Fig','galia_melon':'Galia-Melon','grape':'Grape','grapes':'Grape','grapefruit':'Red-Grapefruit','red_grapefruit':'Red-Grapefruit','guava':'Guava','jackfruit':'Jackfruit','jalapeno':'Jalapeno','kiwi':'Kiwi','kumquat':'Kumquat','lemon':'Lemon','lime':'Lime','longan':'Longan','lychee':'Lychee','mango':{'Mango','Ataulfo-Mango'},'mangosteen':'Mangosteen','nectarine':'Nectarine','orange':'Orange','papaya':'Papaya','passion_fruit':'Passion-Fruit','pear':B('Pear'),'yali_pear':'Asian-Pear','persimmon':'Persimmon','pineapple':'Pineapple','pomegranate':'Pomegranate','pomelo':'Pomelo','prikly_pear':'Prickly-Pear','pumpkin':'Pumpkin','quince':'Quince','rambutan':'Rambutan','raspberry':'Raspberry','strawberry':'Strawberry','tomato':B('Tomato'),'watermelon':'Watermelon','zucchini':'Zucchini',
'peas':'Snow-Pea','ginger':'Ginger','garlic':'Garlic','carrot':'Carrots','beetroot':'Red-Beet','mushroom':B('Mushroom'),'sweet_potato':'Sweet-Potato','plum':'Plum','asparagus':'Asparagus','lettuce':B('Lettuce'),'cauliflower':'Cauliflower','cucumber':'Cucumber','apple':B('Apple'),'turnip':'Turnip','leek':'Leek','onion':B('Onion'),'broccoli':'Broccoli','corn':'Corn','okra':'Okra','peach':'Peach','cabbage':{'Cabbage','Savoy','Red-Cabbage','Napa'},'potato':'Potato','radish':{'Radish','Daikon'},'spinach':'Spinach'}
def rows():
    o=[]; n=collections.Counter()
    for d,t in(('f262','f'),('raw','r')):
        for p in sorted(glob.glob(P+d+'/*.jpg'),key=lambda p:zlib.crc32(os.path.basename(p).encode())):
            c=os.path.basename(p).split('__')[0]
            if c not in F: continue
            s=F[c]; s=s if isinstance(s,set) else {s}; n[(t,c)]+=1
            if n[(t,c)]>(300 if t=='f' and c not in('bottle_gourd','jalapeno') else 450 if t=='f' else 170): continue
            o.append((t+'/'+os.path.basename(p),p,s))
    return o
