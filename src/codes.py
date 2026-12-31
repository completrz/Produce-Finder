"""Builds the code table. Every PLU used by a camera item is looked up in the public IFPS export, never typed blind."""
import csv,re
OFF=re.compile('ANY use in Canada or the U.S'); 
NICE={'PEPPERS (CAPSICUMS)':'Peppers','EGGPLANT (AUBERGINE)':'Eggplant','TANGERINES/MANDARINS':'Mandarin','KIWIFRUIT':'Kiwi','POTATO':'Potato','SWEET POTATO/YAM/KUMARA':'Sweet potato / yam','GINGER ROOT':'Ginger','PAPAYA/PAWPAW':'Papaya','CILANTRO (CHINESE PARSLEY/CORIANDER)':'Cilantro / coriander','CORN':'Corn'}
# plain words for entries whose published text hides them
EXTRA={'4770':'Jumbo','4312':'Small, Ataulfo or honey mango','4961':'Large, Ataulfo or honey mango',
'4080':'','4799':'Large, beefsteak','3151':'Large, beefsteak','3061':'standard code, H-E-B uses 4799 or 3151','4521':'Large, standard code, H-E-B uses 4080',
'4782':'','4093':'','4794':'','4070':'','4079':'','4762':'','4166':'','4784':'standard code, H-E-B uses 4782','4665':'Small, standard code, H-E-B uses 4093','4795':'Large, standard code, H-E-B uses 4794','4572':'Large, standard code, H-E-B uses 4079','4516':'Small, standard code, H-E-B uses 4762','4084':'Large, standard code, H-E-B uses 4762','4071':'Small, standard code, H-E-B uses 4070','4582':'Large, standard code, H-E-B uses 4070','4583':'Large, standard code, H-E-B uses 4070'}
def table(path):
    out=[];seen=set()
    for r in csv.DictReader(open(path)):
        g=r['Commodity'].strip(); v=re.sub(r'\s+',' ',r['Variety']).strip(); s=r['Size'].strip(); rs=r['Restrictions']
        if OFF.search(rs) or g.startswith('FOR USE') or g=='NAME' or v.lower().startswith('retailer assigned') : continue
        n=NICE.get(g) or g.capitalize()
        v=re.sub(r'\s*\((incl|ncl|Includes).*$','',v,flags=re.I)
        if v: n+=', '+v
        note=[] if s.lower() in('','all sizes') else [s]
        if re.search(r'Texas, Arizona and New Mexico in the U\.S\.',rs) and 'Mississippi' not in rs: note.append('grown in TX, AZ or NM')
        elif 'Mississippi' in rs or 'east of Colorado' in rs: note.append('eastern grown')
        a=re.sub(r'\s+',' ',r['Aka']).strip()
        if a and len(a)<60 and a.lower() not in n.lower(): note.append(a.strip('()'))
        if r['Plu'] in EXTRA: note=[EXTRA[r['Plu']]]
        k=(r['Plu'],n)
        if k in seen: continue
        seen.add(k); out.append([r['Plu'],n,', '.join(note),g])
    return out
S=lambda a,b:[['Small',a],['Large',b]]
O=lambda a:[['',a]]
# class -> name, commodity, codes, tip
ITEMS={
'Golden-Delicious':('Golden Delicious apple','APPLES',S('4021','4020')),'Granny-Smith':('Granny Smith apple','APPLES',S('4139','4017')),
'Pink-Lady':('Pink Lady apple','APPLES',S('4128','4130')),'Red-Delicious':('Red Delicious apple','APPLES',S('4015','4016')),'Royal-Gala':('Gala apple','APPLES',S('4133','4135')),
'Avocado':('Avocado','AVOCADOS',S('4046','4225')+[['Jumbo','4770']],'Hass'),'Banana':('Banana','BANANAS',O('4011')),'Kiwi':('Kiwi','KIWIFRUIT',O('4030')),
'Lemon':('Lemon','LEMONS',S('4033','4053')),'Lime':('Lime','LIMES',O('4048')),'Mango':('Mango','MANGO',S('4051','4959'),'Red and green'),
'Cantaloupe':('Cantaloupe','MELON',S('4049','4050')),'Galia-Melon':('Galia melon','MELON',O('4326')),'Honeydew-Melon':('Honeydew','MELON',S('4329','4034')),
'Watermelon':('Watermelon','MELON',[['Seeded','4031'],['Seedless','4032']]),'Nectarine':('Nectarine','NECTARINE',S('4035','4036'),'Yellow flesh'),
'Orange':('Navel orange','ORANGES',S('4013','4012'),'Valencia differs'),'Papaya':('Papaya','PAPAYA/PAWPAW',S('4052','4394')),'Passion-Fruit':('Passion fruit','PASSION FRUIT',O('4397')),
'Peach':('Peach','PEACHES',S('4037','4038'),'Yellow flesh'),'Anjou':('Anjou pear','PEARS',S('4025','4416')),'Conference':('Conference pear','PEARS',O('3017')),
'Kaiser':('Bosc pear','PEARS',S('4026','4413')),'Pineapple':('Pineapple','PINEAPPLE',S('4029','4430')),'Plum':('Plum','PLUMS',[['Black','4040'],['Red','4042']],'Large'),
'Pomegranate':('Pomegranate','POMEGRANATE',S('4445','3440')),'Red-Grapefruit':('Red grapefruit','GRAPEFRUIT',[['TX small','4280'],['TX large','4283']],'Other regions differ'),
'Satsumas':('Mandarin','TANGERINES/MANDARINS',[['Clementine','4450'],['Satsuma','3029']]),
'Asparagus':('Asparagus','ASPARAGUS',O('4080'),'Green'),'Aubergine':('Eggplant','EGGPLANT (AUBERGINE)',O('4081')),'Cabbage':('Cabbage','CABBAGE',O('4069'),'Green'),
'Carrots':('Carrots','CARROTS',[['Loose','4562'],['Bunch','4094']]),'Cucumber':('Cucumber','CUCUMBER',[['Regular','4062'],['English','4593']]),
'Garlic':('Garlic','GARLIC',O('4608')),'Ginger':('Ginger','GINGER ROOT',O('4612')),'Leek':('Leek','LEEKS',O('4629')),'Brown-Cap-Mushroom':('Cremini mushroom','MUSHROOMS',O('4648'),'Brown'),
'Yellow-Onion':('Yellow onion','ONIONS',O('4093')),'Green-Bell-Pepper':('Green bell pepper','PEPPERS (CAPSICUMS)',S('4681','4065')),
'Orange-Bell-Pepper':('Orange bell pepper','PEPPERS (CAPSICUMS)',[['Field','4682'],['Greenhouse','3121']]),'Red-Bell-Pepper':('Red bell pepper','PEPPERS (CAPSICUMS)',[['Field','4088'],['Greenhouse','4688']]),
'Yellow-Bell-Pepper':('Yellow bell pepper','PEPPERS (CAPSICUMS)',[['Field','4680'],['Greenhouse','4689']]),
'Potato':('Potato','POTATO',[['Russet','4072'],['White','4083'],['Yellow','4727']]),'Sweet-Potato':('Sweet potato','SWEET POTATO/YAM/KUMARA',S('4074','4817'),'Red or orange'),
'Red-Beet':('Beets','BEETS',[['Loose','4540'],['Bunch','4539']]),'Beef-Tomato':('Beefsteak tomato','TOMATOES',[['','4799'],['','3151']]),'Regular-Tomato':('Tomato','TOMATOES',S('4063','4064')),
'Vine-Tomato':('Tomato on the vine','TOMATOES',O('4664')),'Zucchini':('Zucchini','SQUASH',O('4067'))}
if __name__=='__main__':
    import sys
    T=table(sys.argv[1]); by={}
    for t in T: by.setdefault(t[0],[]).append(t)
    print(len(T),len(ITEMS))
    for k,v in ITEMS.items():
        for l,c in v[2]:
            m=[t for t in by.get(c,[]) if t[3]==v[1]]
            print(('OK ' if m else 'BAD'),v[0],l,c,'=>',m[0][1:3] if m else by.get(c))
