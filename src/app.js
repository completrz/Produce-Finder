{
const $=i=>document.getElementById(i), D=JSON.parse($('data').textContent);
// D.items: [{name, img, codes:[[label,plu]], group}]  D.plu: [[plu, name, note, group]]
const esc=s=>String(s).replace(/[&<>"']/g,c=>`&#${c.charCodeAt(0)};`);
const NOT=D.items.length, common=new Set(D.items.flatMap(t=>t.codes.map(c=>c[1])));
let org=false, last=null, open=null, run=null;
// std is set (maybe '') only for store codes: organic then uses the published code, never 9 + a store number
const num=(c,std)=>!org?c:std!=null?(std?'9'+std:'None listed'):/^[34]\d{3}$/.test(c)?'9'+c:c;
const big=t=>`<b class="code${t.length>5?' long':''}">${t}</b>`;
// a code can carry its own picture (russet, white and yellow potatoes)
const codes=l=>!l.length?'<div><span>No standard code</span></div>':l.map(([k,c,s,im])=>`<div${l.some(x=>x[3])?' class="kind"':''}>${im?`<img src="${im}" alt="">`:l.some(x=>x[3])?'<i class="nopic">No photo</i>':''}${k?`<span>${esc(k)}</span>`:''}${big(num(c,s))}</div>`).join('');
const plain=([c,n,note,,s])=>`<div class="row plain"><span><b>${esc(n)}</b>${(note=org&&s!=null?(s?'standard organic code':''):note)?`<small>${esc(note)}</small>`:''}</span>${big(num(c,s))}</div>`;

// A store barcode as bars a register can scan (UPC-A). H-E-B lists it without the leading 0 and the check digit, so both are added here.
function bars(c){
  const d=c.padStart(11,'0'), all=d+(10-[...d].reduce((s,x,i)=>s+x*(i%2?1:3),0)%10)%10;
  const L=['0001101','0011001','0010011','0111101','0100011','0110001','0101111','0111011','0110111','0001011'], R=x=>L[x].replace(/./g,b=>1-b);
  const b='101'+[...all.slice(0,6)].map(x=>L[x]).join('')+'01010'+[...all.slice(6)].map(R).join('')+'101';
  const path=[...b.matchAll(/1+/g)].map(m=>`M${m.index+10} 4h${m[0].length}v46h-${m[0].length}z`).join('');
  return `<svg class="bars" viewBox="0 0 115 64" shape-rendering="crispEdges" role="img" aria-label="Barcode ${all}"><path fill="#fff" d="M0 0h115v64H0z"/><path d="${path}"/><text x="57.5" y="60.5" text-anchor="middle">${all[0]} ${all.slice(1,6)} ${all.slice(6,11)} ${all[11]}</text></svg>`;
}

// ---- recognizer ----
async function unpack(id){
  const s=$(id).textContent, r=await fetch('data:application/octet-stream;base64,'+s).catch(()=>null);
  let b; if(r) b=await r.arrayBuffer(); else { const t=atob(s); b=Uint8Array.from(t,c=>c.charCodeAt(0)).buffer; }
  $(id).textContent='';
  return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
async function start(ort,w,m){
  ort.env.wasm.numThreads=1; ort.env.wasm.wasmBinary=w; ort.env.logLevel='error';
  return ort.InferenceSession.create(new Uint8Array(m),{executionProviders:['wasm']});
}
// The recognizer runs in a worker so the camera picture and taps stay smooth. If a browser refuses, it runs in the page.
function background(w,m){
  const code=$('ort').textContent+`\n;${start};let s;onmessage=async e=>{const d=e.data;try{
    if(d.w){s=await start(ort,d.w,d.m);postMessage({n:0})}
    else{const r=await s.run({x:new ort.Tensor('float32',d.x,[2,3,224,224])});postMessage({n:d.n,z:[...r.y.data]})}
  }catch(x){postMessage({n:d.n||0,err:String(x&&x.message||x)})}}`;
  const url=URL.createObjectURL(new Blob([code],{type:'text/javascript'})), k=new Worker(url), wait=new Map(); let n=0;
  const ask=(id,msg)=>new Promise((ok,no)=>{wait.set(id,[ok,no]);k.postMessage({n:id,...msg})});
  k.onmessage=({data:d})=>{const p=wait.get(d.n);wait.delete(d.n);d.err?p?.[1](Error(d.err)):p?.[0](d.z)};
  k.onerror=e=>{e.preventDefault();for(const p of wait.values())p[1](Error(e.message||'worker failed'));wait.clear()};
  return ask(0,{w,m}).then(()=>{URL.revokeObjectURL(url);return x=>ask(++n,{x})},e=>{k.terminate();throw e});
}
const ready=(async()=>{
  const [w,m]=await Promise.all([unpack('wasm'),unpack('model')]);
  try{ run=await background(w,m); }
  catch(e){ console.warn('running in the page: '+e.message); const s=await start(ort,w,m); run=x=>s.run({x:new ort.Tensor('float32',x,[2,3,224,224])}).then(r=>[...r.y.data]); window.__inPage=true; }
  $('status').textContent=''; window.__ready=true;
})();
ready.catch(e=>{console.error(e);$('status').textContent='Photo recognition could not start on this device. Search below still works.'});

const canvas=(a,b)=>Object.assign(document.createElement('canvas'),{width:a,height:b});
function shrink(src,w,h,to){   // halve until close, so small details blend instead of breaking up
  while(Math.min(w,h)>2*to){ const c=canvas(w=Math.round(w/2),h=Math.round(h/2)); c.getContext('2d').drawImage(src,0,0,w,h); src=c; }
  return [src,w,h];
}
function views(img){           // the middle square and the whole photo, same as training
  const [src,w,h]=shrink(img,img.naturalWidth||img.width,img.naturalHeight||img.height,224), N=224*224, o=new Float32Array(2*3*N);
  const s=canvas(32,32).getContext('2d',{willReadFrequently:true}); s.imageSmoothingQuality='high'; s.drawImage(src,0,0,32,32);
  const e=s.getImageData(0,0,32,32).data, sum=[0,0,0];
  for(let k=0;k<32;k++) for(const [x,y] of [[k,0],[k,31],[0,k],[31,k]]) for(let j=0;j<3;j++) sum[j]+=e[(y*32+x)*4+j]/128;
  const a=Math.min(w,h)*.9, m=Math.max(w,h);
  for(let v=0;v<2;v++){
    const x=canvas(224,224).getContext('2d',{willReadFrequently:true}); x.imageSmoothingQuality='high';
    if(v){ const f=224/m; x.fillStyle=`rgb(${sum.map(Math.round)})`; x.fillRect(0,0,224,224); x.drawImage(src,(224-w*f)/2,(224-h*f)/2,w*f,h*f); }
    else x.drawImage(src,(w-a)/2,(h-a)/2,a,a,0,0,224,224);
    const p=x.getImageData(0,0,224,224).data;
    for(let i=0;i<N;i++) for(let j=0;j<3;j++) o[(v*3+j)*N+i]=p[i*4+j]/127.5-1;
  }
  return o;
}
let queue=Promise.resolve();   // one picture at a time
async function predict(img){
  await ready;
  const x=views(img), z=await (queue=queue.catch(()=>{}).then(()=>run(x))), m=Math.max(...z), e=z.map(v=>Math.exp((v-m)*D.scale)), t=e.reduce((a,b)=>a+b);
  for(const [a,b] of D.merge){ e[b]+=e[a]; e[a]=0; }
  return e.map((v,i)=>[i,v/t]).sort((a,b)=>b[1]-a[1]);
}
async function scan(url){
  if($('picks').classList.contains('busy')) return;
  $('picks').classList.add('busy'); $('status').textContent=run?'Looking…':'Loading the recognizer…';
  try{
    const im=new Image(); im.src=url; await im.decode();
    const p=await predict(im); last=p; $('shot').src=url;
    const top=p[0], none=top[0]===NOT;
    $('rt').textContent=none?'This may not be loose produce':top[1]<D.sure?'Not sure, check these':'Closest matches';
    $('rp').textContent=none?'Closest guesses are below. Try another photo or search by name.':top[1]<D.sure?'Compare the pictures, or retake the photo closer up.':'Tap the one that matches the item.';
    open=null; from=null; org=false; $('q').value=''; draw(); $('result').scrollIntoView({block:'start'});
    $('status').textContent='';
  }catch(e){ console.error(e); $('status').textContent=run?'That photo could not be opened. Try another one.':'Photo recognition could not start on this device. Search below still works.'; }
  $('picks').classList.remove('busy');
}

// ---- camera: opened in the page so the rear lens can be asked for by name. The phone's own camera app may ignore that request. ----
let stream=null, front=false, liveNo=0, plainCam=!navigator.mediaDevices?.getUserMedia, turn=0;
const stopCam=()=>{turn++;liveNo++;stream?.getTracks().forEach(t=>t.stop());stream=null;$('lens').srcObject=null};
const closeCam=()=>{stopCam();if($('camera').open)$('camera').close()};
async function lens(){
  stopCam(); const my=turn, size={width:{ideal:1920},height:{ideal:1080}}, want=front?'user':'environment'; let s;
  try{ s=await navigator.mediaDevices.getUserMedia({audio:false,video:{...size,facingMode:{exact:want}}}); }
  catch(e){ if(e.name==='NotAllowedError'||my!==turn) throw e; s=await navigator.mediaDevices.getUserMedia({audio:false,video:{...size,facingMode:want}}); }
  if(my!==turn){s.getTracks().forEach(t=>t.stop());return}
  stream=s; const v=$('lens'); v.srcObject=s; v.classList.toggle('mirror',s.getVideoTracks()[0].getSettings().facingMode==='user'); await v.play(); live();
}
$('cam').onclick=async e=>{
  if(plainCam) return;                    // no in-page camera here: let the phone's own camera open
  e.preventDefault(); if($('camera').open) return; $('camera').showModal(); front=false;
  try{ await lens(); }catch(err){ if(!$('camera').open) return; console.warn(err.name); plainCam=true; closeCam(); $('status').textContent=err.name==='NotAllowedError'?'Camera access is off for this page. Tap Take photo again to use the phone camera.':'The camera could not start here. Tap Take photo again to use the phone camera.'; }
};
const frame=()=>{const v=$('lens'); if(!v.videoWidth) return null; const c=canvas(v.videoWidth,v.videoHeight); c.getContext('2d').drawImage(v,0,0); return c};
$('snap').onclick=()=>{const c=frame(); if(!c) return; closeCam(); scan(c.toDataURL('image/jpeg',.92))};

// ---- live matches: a switch on the camera screen, off until turned on, then remembered on this device ----
try{ $('lsw').checked=localStorage.getItem('live')==='1'; }catch{}
let seen=null, shown=[], movedAt=0;    // seen: running average of the checks. shown: the items listed now
const list=l=>{
  if(String(l)===String(shown)) return;
  shown=l; movedAt=performance.now();
  $('ll').innerHTML=l.map(i=>{const t=D.items[i], k=t.codes, im=t.img||k.find(c=>c[3])?.[3];
    return `<button class="lr" data-i="${i}">${im?`<img src="${im}" alt="">`:'<i class="nopic">No photo</i>'}<b>${esc(t.name)}</b>${k.length===1?`<span class="code">${k[0][1]}</span>`:k.length?`<small>${k.length} codes</small>`:''}</button>`}).join('');
};
// A bare steel scanner reads as "Granny Smith apple" to the model. A real one always has green in the picture, bare steel does not.
const GREEN=D.items.findIndex(t=>t.name==='Granny Smith apple');
function hasGreen(c){
  const x=canvas(64,64).getContext('2d',{willReadFrequently:true}); x.drawImage(c,0,0,64,64);
  const d=x.getImageData(0,0,64,64).data; let n=0;
  for(let i=0;i<d.length;i+=4){ const r=d[i],g=d[i+1],b=d[i+2],m=Math.max(r,g,b); if(m>50&&g>=r*.95&&g-b>.2*m) n++; }
  return n/4096>.04;
}
async function live(){
  const my=++liveNo, on=$('lsw').checked, off=()=>my!==liveNo, say=t=>{if($('lh').textContent!==t)$('lh').textContent=t};
  $('lh').hidden=$('ll').hidden=!on; seen=null; list([]); if(!on||!stream) return;
  say(run?'Point at one item, close up.':'Loading the recognizer…');
  let top=-1, same=0, empty=0;
  try{
    await ready;
    while(!off()){
      const t0=performance.now(), c=frame();
      if(c){
        const p=await predict(c); if(off()) return;
        const a=new Array(p.length); for(const [i,v] of p) a[i]=seen?(seen[i]+v)/2:v; seen=a;
        const s=a.map((v,i)=>[i,v]).sort((x,y)=>y[1]-x[1]), [i,v]=s[0];
        same=i===top?same+1:1; top=i;
        if(i===NOT||v<.3||(i===GREEN&&!hasGreen(c))){ if(++empty>1){ list([]); say('Point at one item, close up.'); } }
        else{
          empty=0;
          const steady=v>=D.sure&&same>2;
          // once steady, the list stays put until something else comes first twice in a row
          if(!(steady&&shown[0]===i)&&(same>1||!shown.length)) list(best(s).slice(0,3));
          say(steady?'Tap the match.':'Hold steady, still checking.');
        }
      }
      await new Promise(r=>setTimeout(r,Math.max(200,700-(performance.now()-t0))));
    }
  }catch(e){ console.error(e); if(!off()){ list([]); say('Live matches could not run here. Take a photo instead.'); } }
}
$('lsw').onchange=()=>{try{localStorage.setItem('live',$('lsw').checked?'1':'0')}catch{} live()};
$('ll').onclick=e=>{
  const b=e.target.closest('.lr'), c=frame(); if(!b||!c||performance.now()-movedAt<350) return;   // the list just changed under the finger
  last=seen.map((v,i)=>[i,v]).sort((x,y)=>y[1]-x[1]); $('shot').src=c.toDataURL('image/jpeg',.85); closeCam();
  $('rt').textContent='Closest matches'; $('rp').textContent='Tap the one that matches the item.'; $('status').textContent='';
  org=false; from=null; $('q').value=''; open=+b.dataset.i; draw(); $('detail').scrollIntoView({block:'start'}); $('dn').focus({preventScroll:true});
};
$('flip').onclick=()=>{front=!front; lens().catch(()=>{front=!front;lens().catch(closeCam)})};
$('shut').onclick=closeCam; $('camera').onclose=stopCam;
document.addEventListener('visibilitychange',()=>{if(document.hidden) closeCam()});

for(const i of ['cam','lib']) $(i).onchange=e=>{const f=e.target.files[0]; if(f){const r=new FileReader();r.onload=()=>scan(r.result);r.readAsDataURL(f)} e.target.value=''};

$('credits').innerHTML=D.credits.map(c=>`<p>${esc(c)}</p>`).join('');

// ---- screens ----
// The best matches. A look-alike (cantaloupe and honeydew, sweet and yellow onion) always comes with its partner, right after it.
function best(p){
  const l=p.map(x=>x[0]).filter(i=>i!==NOT), r=l.slice(0,D.show);
  for(const q of D.pairs){
    const at=r.findIndex(i=>q.includes(i)); if(at<0) continue;
    const other=q[0]===r[at]?q[1]:q[0], was=r.indexOf(other);
    if(was>=0) r.splice(was,1);
    r.splice(at+1,0,other);
  }
  return r.slice(0,Math.max(D.show,...D.pairs.map(q=>Math.max(...q.map(i=>r.indexOf(i)))+1)));
}
function draw(){
  document.querySelectorAll('[data-org]').forEach(b=>b.setAttribute('aria-pressed',String((b.dataset.org==='1')===org)));
  $('result').hidden=!last||open!==null; $('detail').hidden=open===null;
  if(last) $('matches').innerHTML=best(last).map((i,n)=>{const t=D.items[i];
    const kinds=t.codes.some(c=>c[3]);
    return `<button class="row ${n?'':'first'}${kinds?' kinds':''}" data-i="${i}">${kinds?'':t.img?`<img src="${t.img}" alt="">`:'<i class="nopic">No photo</i>'}<span><h3>${esc(t.name)}</h3>${t.tip?`<small>${esc(t.tip)}</small>`:''}</span><span class="codes">${codes(t.codes)}</span></button>`}).join('');
  if(open!==null){ const t=D.items[open], own=new Set(t.codes.map(c=>c[1])), o=D.plu.filter(p=>p[3]===t.group&&!own.has(p[0]));
    $('dn').textContent=t.name; $('dc').innerHTML=codes(t.codes)+t.codes.filter(c=>c[0]==='Barcode'&&!org).map(c=>bars(c[1])).join(''); $('dr').innerHTML=o.map(plain).join(''); $('dh').hidden=!o.length; }
  find();
}
$('matches').onclick=e=>{const b=e.target.closest('.row'); if(b){from=null;open=+b.dataset.i; draw(); $('detail').scrollIntoView({block:'start'}); $('dn').focus({preventScroll:true})}};
let from=null;      // where the page was when a picture was tapped
$('back').onclick=()=>{open=null;draw(); if(from!==null) scrollTo(0,from); else $('result').scrollIntoView({block:'start'}); from=null};
// every item as a picture, for finding one by eye
const tile=i=>{
  const t=D.items[i], k=t.codes, im=t.img||k.find(c=>c[3])?.[3], c=k[0]?.[1];
  return `<button class="tile" data-i="${i}"><img src="${im}" alt="" decoding="async"><b>${esc(t.name)}</b>${k.length===1?`<span class="code${c.length>5?' long':''}">${c}</span>`:`<small>${k.length} codes</small>`}</button>`};
$('cats').innerHTML=['All',...D.cats.map(c=>c[0])].map((n,i)=>`<button data-c="${i}" aria-pressed="${!i}">${n}</button>`).join('');
$('groups').innerHTML=D.cats.map(([n,l])=>`<section><h3>${n}</h3><div class="tiles">${l.map(tile).join('')}</div></section>`).join('');
$('cats').onclick=e=>{
  const b=e.target.closest('button'); if(!b) return; const n=+b.dataset.c;
  for(const x of $('cats').children) x.setAttribute('aria-pressed',String(x===b));
  [...$('groups').children].forEach((g,i)=>g.hidden=n>0&&i!==n-1);
  $('cats').scrollTo({left:b.offsetLeft-($('cats').clientWidth-b.offsetWidth)/2,behavior:'smooth'});
  const y=$('all').getBoundingClientRect().top; if(y<0) scrollBy(0,y);
};
$('all').onclick=e=>{const b=e.target.closest('.tile'); if(!b) return; from=scrollY; org=false; open=+b.dataset.i; draw(); $('detail').scrollIntoView({block:'start'}); $('dn').focus({preventScroll:true})};
document.addEventListener('click',e=>{const b=e.target.closest('[data-org]'); if(b){org=b.dataset.org==='1';draw()}});
$('none').onclick=()=>{$('q').focus();$('search').scrollIntoView({block:'start'})};

// ---- search ----
const fold=s=>s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'');
const stem=w=>w.length>3?w.replace(/(oes|ies|s)$/,x=>x==='oes'?'o':x==='ies'?'y':''):w;
function find(){
  const q=fold($('q').value.trim()); $('qorg').hidden=!q; $('all').hidden=!!q; if(!q){$('hits').innerHTML='';return}
  const ws=q.split(/[\s,]+/).map(stem), nine=/^9\d{4}$/.test(q)?q.slice(1):null, r=[];
  for(const p of D.plu){
    const n=p.key??=fold(p[1]+' '+(p[2]||'')+' '+p[1].replace(/ /g,''));
    if(p[0].startsWith(nine||q)) r.push([1,p]);
    else if(ws.every(w=>new RegExp('(^|[^a-z0-9])'+w.replace(/[^a-z0-9]/g,'.')).test(n))) r.push([2+(n.startsWith(ws[0])?0:1)+(common.has(p[0])?0:.5)+n.length/1000,p]);
  }
  r.sort((a,b)=>a[0]-b[0]);
  $('hits').innerHTML=r.length?r.slice(0,40).map(x=>plain(x[1])).join('')+(r.length>40?`<p>Showing 40 of ${r.length}. Add another word to narrow it down.</p>`:''):'<p style="padding:14px 0">No code found. Try a shorter word, or ask a lead.</p>';
}
$('q').oninput=find;

draw();
window.__predict=predict; // used by the accuracy test
}
