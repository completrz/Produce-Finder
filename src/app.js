{
const $=i=>document.getElementById(i), D=JSON.parse($('data').textContent);
// D.items: [{name, img, codes:[[label,plu]], group}]  D.plu: [[plu, name, note, group]]
const esc=s=>String(s).replace(/[&<>"']/g,c=>`&#${c.charCodeAt(0)};`);
const NOT=D.items.length, common=new Set(D.items.flatMap(t=>t.codes.map(c=>c[1])));
let org=false, last=null, open=null, sess=null;
// std is set (maybe '') only for store codes: organic then uses the published code, never 9 + a store number
const num=(c,std)=>!org?c:std!=null?(std?'9'+std:'None listed'):/^[34]\d{3}$/.test(c)?'9'+c:c;
const big=t=>`<b class="code${t.length>5?' long':''}">${t}</b>`;
// a code can carry its own picture (russet, white and yellow potatoes)
const codes=l=>!l.length?'<div><span>No standard code</span></div>':l.map(([k,c,s,im])=>`<div${l.some(x=>x[3])?' class="kind"':''}>${im?`<img src="${im}" alt="">`:l.some(x=>x[3])?'<i class="nopic">No photo</i>':''}${k?`<span>${esc(k)}</span>`:''}${big(num(c,s))}</div>`).join('');
const plain=([c,n,note,,s])=>`<div class="row plain"><span><b>${esc(n)}</b>${(note=org&&s!=null?(s?'standard organic code':''):note)?`<small>${esc(note)}</small>`:''}</span>${big(num(c,s))}</div>`;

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
  $('status').textContent=''; window.__ready=true;
})();
ready.catch(e=>{console.error(e);$('status').textContent='Photo recognition could not start on this device. Search below still works.'});

const canvas=(a,b)=>Object.assign(document.createElement('canvas'),{width:a,height:b});
function shrink(src,w,h,to){   // halve until close, so small details blend instead of breaking up
  while(Math.min(w,h)>2*to){ const c=canvas(w=Math.round(w/2),h=Math.round(h/2)); c.getContext('2d').drawImage(src,0,0,w,h); src=c; }
  return [src,w,h];
}
function views(img){           // the middle square and the whole photo, same as training
  const [src,w,h]=shrink(img,img.naturalWidth,img.naturalHeight,224), N=224*224, o=new Float32Array(2*3*N);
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
async function predict(img){
  await ready;
  const r=await sess.run({x:new ort.Tensor('float32',views(img),[2,3,224,224])}), z=[...r.y.data], m=Math.max(...z), e=z.map(v=>Math.exp((v-m)*D.scale)), t=e.reduce((a,b)=>a+b);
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
    $('status').textContent='';
  }catch(e){ console.error(e); $('status').textContent=sess?'That photo could not be opened. Try another one.':'Photo recognition could not start on this device. Search below still works.'; }
  $('picks').classList.remove('busy');
}

// ---- camera: opened in the page so the rear lens can be asked for by name. The phone's own camera app may ignore that request. ----
let stream=null, front=false, plainCam=!navigator.mediaDevices?.getUserMedia, turn=0;
const stopCam=()=>{turn++;stream?.getTracks().forEach(t=>t.stop());stream=null;$('lens').srcObject=null};
const closeCam=()=>{stopCam();if($('camera').open)$('camera').close()};
async function lens(){
  stopCam(); const my=turn, size={width:{ideal:1920},height:{ideal:1080}}, want=front?'user':'environment'; let s;
  try{ s=await navigator.mediaDevices.getUserMedia({audio:false,video:{...size,facingMode:{exact:want}}}); }
  catch(e){ if(e.name==='NotAllowedError'||my!==turn) throw e; s=await navigator.mediaDevices.getUserMedia({audio:false,video:{...size,facingMode:want}}); }
  if(my!==turn){s.getTracks().forEach(t=>t.stop());return}
  stream=s; const v=$('lens'); v.srcObject=s; v.classList.toggle('mirror',s.getVideoTracks()[0].getSettings().facingMode==='user'); await v.play();
}
$('cam').onclick=async e=>{
  if(plainCam) return;                    // no in-page camera here: let the phone's own camera open
  e.preventDefault(); if($('camera').open) return; $('camera').showModal(); front=false;
  try{ await lens(); }catch(err){ if(!$('camera').open) return; console.warn(err.name); plainCam=true; closeCam(); $('status').textContent=err.name==='NotAllowedError'?'Camera access is off for this page. Tap Take photo again to use the phone camera.':'The camera could not start here. Tap Take photo again to use the phone camera.'; }
};
$('snap').onclick=()=>{const v=$('lens'); if(!v.videoWidth) return; const c=canvas(v.videoWidth,v.videoHeight); c.getContext('2d').drawImage(v,0,0); closeCam(); scan(c.toDataURL('image/jpeg',.92))};
$('flip').onclick=()=>{front=!front; lens().catch(()=>{front=!front;lens().catch(closeCam)})};
$('shut').onclick=closeCam; $('camera').onclose=stopCam;
document.addEventListener('visibilitychange',()=>{if(document.hidden) closeCam()});

for(const i of ['cam','lib']) $(i).onchange=e=>{const f=e.target.files[0]; if(f){const r=new FileReader();r.onload=()=>scan(r.result);r.readAsDataURL(f)} e.target.value=''};

$('credits').innerHTML=D.credits.map(c=>`<p>${esc(c)}</p>`).join('');

// ---- screens ----
// The best matches. A look-alike (cantaloupe and honeydew) always comes with its partner, right after it.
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
  for(const p of D.plu){
    const n=p.key??=fold(p[1]+' '+(p[2]||''));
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
