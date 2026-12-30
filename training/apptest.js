// Scores the real HTML app on every held-out produce photo, full-size originals
const {chromium}=require('playwright'),fs=require('fs');const D=(process.env.GROCERY_DATASET||'GroceryStoreDataset/dataset')+'/';
(async()=>{const m=JSON.parse(fs.readFileSync(__dirname+'/meta.json')),N=m.labels.length-1,T=m.test.filter(t=>t[1]<N);const b=await chromium.launch();let i=0,a=0,c=0,err=0,n=0;const net=[];
await Promise.all([0,1,2,3].map(async()=>{const p=await b.newPage();p.on('request',r=>/^http/.test(r.url())&&net.push(r.url()));await p.goto('file://'+require('path').resolve(__dirname,'../produce-finder.html'));await p.waitForFunction(()=>/Ready/.test(document.getElementById('status').textContent));
while(i<T.length){const [q,y]=T[i++];try{const r=await p.evaluate(async s=>{const im=new Image();im.src=s;await im.decode();return (await __predict(im)).map(x=>x[0])},'data:image/jpeg;base64,'+fs.readFileSync(D+q,'base64'));const k=r.filter(x=>x<N);n++;a+=k[0]===y;c+=k.slice(0,3).includes(y)}catch(e){err++;console.log(e.message.slice(0,200))}}}));
console.log({n,top1:a/n,top3:c/n,err,net:net.length});await b.close()})()
