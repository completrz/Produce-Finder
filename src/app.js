{
const $=i=>document.getElementById(i), D=JSON.parse($('data').textContent);
// D.items: [{name, img, codes:[[label,plu]], group}]  D.plu: [[plu, name, note, group]]
const esc=s=>String(s).replace(/[&<>"']/g,c=>`&#${c.charCodeAt(0)};`);
const NOT=D.items.length, common=new Set(D.items.flatMap(t=>t.codes.map(c=>c[1])));
let org=false, last=null, open=null, sess=null, store=[];
const num=c=>org&&/^[34]\d{3}$/.test(c)?'9'+c:c;
const codes=l=>l.map(([k,c])=>`<div>${k?`<span>${esc(k)}</span>`:''}<b class="code">${num(c)}</b></div>`).join('');
const plain=([c,n,note,g])=>`<div class="row plain"><span><b>${esc(n)}</b>${note?`<small>${esc(note)}</small>`:''}</span><b class="code">${esc(g==='store'?c:num(c))}</b></div>`;

// ---- recognizer ----
async function unpack(id){
  const s=$(id).textContent, r=await fetch('data:application/octet-stream;base64,'+s).catch(()=>null);
  let b; if(r) b=await r.arrayBuffer(); else { const t=atob(s); b=Uint8Array.from(t,c=>c.charCodeAt(0)).buffer; }
  $(id).textContent='';
  return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
const ready=(async()=>{
  const [w,m]=await Promise.all([unpack('wasm'),unpack('model')]);
  ort.env.wasm.numThreads=1; ort.env.wasm.wasmBinary=w; ort.env.logLevel='error';
  sess=await ort.InferenceSession.create(new Uint8Array(m),{executionProviders:['wasm']});
  $('status').textContent='Ready. Works best with one item filling the photo.';
})();
ready.catch(e=>{console.error(e);$('status').textContent='Photo recognition could not start on this device. Search below still works.'});

function pixels(img){           // short side to 256, middle 224 square, same as training
  let w=img.naturalWidth,h=img.naturalHeight,src=img; const k=256/Math.min(w,h);
  const W=Math.round(w*k),H=Math.round(h*k), mk=(a,b)=>Object.assign(document.createElement('canvas'),{width:a,height:b});
  while(w>2*W){ const c=mk(w=Math.round(w/2),h=Math.round(h/2)); c.getContext('2d').drawImage(src,0,0,w,h); src=c; }
  const c=mk(224,224),x=c.getContext('2d',{willReadFrequently:true}); x.imageSmoothingQuality='high';
  x.drawImage(src,-Math.round((W-224)/2),-Math.round((H-224)/2),W,H);
  const p=x.getImageData(0,0,224,224).data,o=new Float32Array(3*224*224),M=[.485,.456,.406],S=[.229,.224,.225];
  for(let i=0;i<224*224;i++) for(let j=0;j<3;j++) o[j*224*224+i]=(p[i*4+j]/255-M[j])/S[j];
  return o;
}
async function predict(img){
  await ready;
  const r=await sess.run({x:new ort.Tensor('float32',pixels(img),[1,3,224,224])}), z=[...r.y.data], m=Math.max(...z), e=z.map(v=>Math.exp((v-m)*D.scale)), t=e.reduce((a,b)=>a+b);
  return e.map((v,i)=>[i,v/t]).sort((a,b)=>b[1]-a[1]);
}
async function scan(url){
  if($('picks').classList.contains('busy')) return;
  $('picks').classList.add('busy'); $('status').textContent=sess?'Looking…':'Loading the recognizer…';
  try{
    const im=new Image(); im.src=url; await im.decode();
    const p=await predict(im); last=p; $('shot').src=url;
    const top=p[0], none=top[0]===NOT;
    $('rt').textContent=none?'This may not be loose produce':top[1]<D.sure?'Not sure, check these':'Closest matches';
    $('rp').textContent=none?'Closest guesses are below. Try another photo or search by name.':top[1]<D.sure?'Compare the pictures, or retake the photo closer up.':'Tap the one that matches the item.';
    open=null; org=false; $('q').value=''; draw(); $('result').scrollIntoView({block:'start'});
    $('status').textContent='Ready for the next item.';
  }catch(e){ console.error(e); $('status').textContent=sess?'That photo could not be opened. Try another one.':'Photo recognition could not start on this device. Search below still works.'; }
  $('picks').classList.remove('busy');
}
for(const i of ['cam','lib']) $(i).onchange=e=>{const f=e.target.files[0]; if(f){const r=new FileReader();r.onload=()=>scan(r.result);r.readAsDataURL(f)} e.target.value=''};
$('tries').innerHTML=D.tries.map((t,i)=>`<button data-i="${i}" aria-label="Test photo ${i+1}"><img src="${t}" alt=""></button>`).join('');
$('tries').onclick=e=>{const b=e.target.closest('button'); if(b) scan(D.tries[b.dataset.i])};

// ---- screens ----
function draw(){
  document.querySelectorAll('[data-org]').forEach(b=>b.setAttribute('aria-pressed',String((b.dataset.org==='1')===org)));
  $('result').hidden=!last||open!==null; $('detail').hidden=open===null;
  if(last) $('matches').innerHTML=last.filter(x=>x[0]!==NOT).slice(0,3).map(([i],n)=>{const t=D.items[i];
    return `<button class="row ${n?'':'first'}" data-i="${i}"><img src="${t.img}" alt=""><span><h3>${esc(t.name)}</h3>${t.tip?`<small>${esc(t.tip)}</small>`:''}</span><span class="codes">${codes(t.codes)}</span></button>`}).join('');
  if(open!==null){ const t=D.items[open], own=new Set(t.codes.map(c=>c[1])), o=D.plu.filter(p=>p[3]===t.group&&!own.has(p[0]));
    $('dn').textContent=t.name; $('dc').innerHTML=codes(t.codes); $('dr').innerHTML=o.map(plain).join(''); $('dh').hidden=!o.length; }
  find();
}
$('matches').onclick=e=>{const b=e.target.closest('.row'); if(b){open=+b.dataset.i; draw(); $('detail').scrollIntoView({block:'start'}); $('dn').focus({preventScroll:true})}};
$('back').onclick=()=>{open=null;draw();$('result').scrollIntoView({block:'start'})};
document.addEventListener('click',e=>{const b=e.target.closest('[data-org]'); if(b){org=b.dataset.org==='1';draw()}});
$('none').onclick=()=>{$('q').focus();$('search').scrollIntoView({block:'start'})};

// ---- search ----
const fold=s=>s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'');
const stem=w=>w.length>3?w.replace(/(oes|ies|s)$/,x=>x==='oes'?'o':x==='ies'?'y':''):w;
function find(){
  const q=fold($('q').value.trim()); $('qorg').hidden=!q; if(!q){$('hits').innerHTML='';return}
  const ws=q.split(/[\s,]+/).map(stem), nine=/^9\d{4}$/.test(q)?q.slice(1):null, r=[];
  for(const p of [...store,...D.plu]){
    const n=p.key??=fold(p[1]+' '+(p[2]||'')), i=p[3]==='store'?0:1;
    if(p[0].startsWith(nine||q)) r.push([i,p]);
    else if(ws.every(w=>new RegExp('(^|[^a-z0-9])'+w.replace(/[^a-z0-9]/g,'.')).test(n))) r.push([i*2+(n.startsWith(ws[0])?0:1)+(common.has(p[0])?0:.5)+n.length/1000,p]);
  }
  r.sort((a,b)=>a[0]-b[0]);
  $('hits').innerHTML=r.length?r.slice(0,40).map(x=>plain(x[1])).join('')+(r.length>40?`<p>Showing 40 of ${r.length}. Add another word to narrow it down.</p>`:''):'<p style="padding:14px 0">No code found. Try a shorter word, or ask a lead.</p>';
}
$('q').oninput=find;

// ---- store codes (this device only) ----
const parse=t=>t.split('\n').map(l=>l.match(/^\s*(\d{3,6})\s*[,\t]\s*(.+?)\s*$/)).filter(Boolean).map(m=>[m[1],m[2],'Store code','store']);
try{$('own').value=localStorage.getItem('storeCodes')||''}catch{}
store=parse($('own').value);
$('save').onclick=()=>{ store=parse($('own').value); let ok=true; try{localStorage.setItem('storeCodes',$('own').value)}catch{ok=false}
  const bad=$('own').value.split('\n').filter(l=>l.trim()).length-store.length;
  $('saved').textContent=`${store.length} saved${bad?`, ${bad} lines could not be read`:''}${ok?'':' until you close this page'}.`; find(); };

$('facts').innerHTML=D.facts.map(([a,b])=>`<div><b>${esc(a)}</b><span>${esc(b)}</span></div>`).join('');
$('limits').textContent=D.limits;
$('knows').textContent=D.items.map(t=>t.name).sort().join(', ')+'.';
draw();
window.__predict=predict; // used by the accuracy test
}
