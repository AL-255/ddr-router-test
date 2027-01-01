import { initialBoard, layoutJSON, bounds, clamp, distance, snap, place, project, simplify, occupied,
         resizeBoard, layerColors, viaColor, shareGuide, sharedKeys, minimumWidth } from './board.mjs';
import { frame as boardFrame, paint, hitWire } from './render.mjs';

import { scenarios, examples, loadExample, inputs } from './scenarios.mjs';
import { setupCatalog, updateExample } from './catalog.mjs';
import { commandStats } from './lengths.mjs';

const $ = id => document.getElementById(id);
const canvas = $('board');
const icon = name => '<svg aria-hidden="true"><use href="./icons.svg#'+name+'"/></svg>';
for (const el of document.querySelectorAll('[data-icon]')) {
  if (el.tagName==='I') el.outerHTML=icon(el.dataset.icon);
  else el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon));
}

let toastTimeout;
function toast(message,ms=3200) {
  clearTimeout(toastTimeout);
  $('toast').hidden=false;
  $('toast').textContent=message;
  if (ms) toastTimeout=setTimeout(()=>$('toast').hidden=true,ms);
}

const sources={};
for (const {key} of scenarios) {
  const response=await fetch('./'+key+'.json');
  if (!response.ok) {toast('Board data unavailable',0);throw Error('Missing '+key+' scenario');}
  sources[key]=await response.json();
}
let source=sources.zynq,model=initialBoard(source), frame;
const ui={selected:'byte0',keys:['byte0'],multi:false,component:null,showAll:true,byLayer:false,tool:'select',hover:null};
$('front').style.color=layerColors[0];
$('back').style.color=layerColors[1];
$('via').style.color=viaColor;
const view={zoom:1,x:0,y:0};
const history=[], future=[];
let drag=null, worker=null, workerTimeout=null, rangeStart=null;
const active=()=>model.groups.find(g=>g.key===ui.selected);
const chip=()=>model.chips.find(c=>c.ref===ui.component);
const record=()=>({model:structuredClone(model),selected:ui.selected,keys:ui.keys.slice(),component:ui.component});
const syncGuide=()=>shareGuide(model,ui.keys,active());
const selectedGroups=()=>model.groups.filter(group=>ui.keys.includes(group.key));
const pairGroups=()=>selectedGroups().filter(group=>group.kind!=='bus');
let dataCount=0;
const redraw=()=>{frame=paint(canvas,model,view,ui);};
const maxZoom=()=>Math.max(5,Math.max(model.width,model.height)/10);
const resetView=()=>Object.assign(view,{x:0,y:0,zoom:1});
function fitLayout(force=false) {
  const [l,t,r,b]=occupied(model);
  const w=canvas.clientWidth,h=canvas.clientHeight;
  const base=boardFrame(model,{zoom:1,x:0,y:0},w,h).s;
  const scale=boardFrame({width:r-l+5,height:b-t+5},{zoom:1,x:0,y:0},w,h).s;
  resetView();
  if (!force && scale<4*base) return;
  view.zoom=clamp(scale/base,1,maxZoom());
  view.x=(model.width-l-r)*.5*base*view.zoom;
  view.y=(model.height-t-b)*.5*base*view.zoom;
}
const expand=()=>{if (resizeBoard(model)) fitLayout();};

function update() {
  updateExample(model,!!worker);
  const g=active(), c=chip();
  const selected=ui.keys.map(k=>model.routes[k]).filter(Boolean);
  const result=selected.length===ui.keys.length ? {
    nets:selected.reduce((n,r)=>n+r.nets,0),
    length:selected.reduce((n,r)=>n+r.length,0),
    vias:selected.reduce((n,r)=>n+r.vias,0),
    seconds:Math.max(...selected.map(r=>r.seconds)),
    adjustment:[...new Set(selected.map(r=>r.adjustment).filter(Boolean))].join(' · '),
  } : null;
  $('left').disabled=$('right').disabled=!c;
  $('undo').disabled=!history.length;
  $('redo').disabled=!future.length;
  const percent=Math.round(view.zoom*100);
  $('scale').textContent=percent<10000 ? percent+'%' : view.zoom.toExponential(0).replace('+','')+'×';
  $('scale').title=percent+'%';
  $('minus').disabled=view.zoom<=.05;
  $('plus').disabled=view.zoom>=maxZoom();
  $('boardSize').textContent=model.width+' × '+model.height+' mm';
  $('colorBy').setAttribute('aria-pressed',ui.byLayer);
  $('colorBy').setAttribute('aria-label',ui.byLayer?'Color by group':'Color by layer');
  $('legend').hidden=!ui.byLayer;
  $('colorLabel').hidden=ui.byLayer;
  $('visible').innerHTML=icon(ui.showAll?'Eye':'EyeOff');
  $('visible').setAttribute('aria-label',ui.showAll?'Isolate selected group':'Show all groups');
  $('visible').setAttribute('aria-pressed',ui.showAll);
  $('multi').setAttribute('aria-pressed',ui.multi);
  const linked=g.shared && g.shared===ui.keys.slice().sort().join('+');
  $('sharedRow').hidden=ui.keys.length<2;
  $('selectionSize').textContent=ui.keys.length+' groups';
  $('linkGroups').hidden=!!linked;
  $('unlinkGroups').hidden=!linked;
  $('guideTitle').textContent=linked?'Shared guide':'Routing guide';
  const pairs=pairGroups();
  $('pairRow').hidden=!pairs.length;
  $('pairName').textContent=pairs.length===1 ? (pairs[0].kind==='clock'?'CK':'DQS') : pairs.length+' pairs';
  $('differential').checked=pairs.every(group=>group.differential);
  $('differential').indeterminate=pairs.some(group=>group.differential) && !$('differential').checked;
  const clock=pairs.find(g=>g.kind==='clock');
  $('splitRow').hidden=!clock?.differential || clock.refs.length!==2;
  $('splitClock').checked=!!clock?.split;
  for (const b of $('groups').children) {
    const key=b.dataset.key, done=!!model.routes[key];
    b.setAttribute('aria-pressed',ui.keys.includes(key) && !c);
    b.classList.toggle('linked',!!model.groups.find(group=>group.key===key).shared);
    b.classList.toggle('done',done);
    const guided=!!model.groups.find(group=>group.key===key).path.length;
    b.classList.toggle('guided',guided);
    b.querySelector('svg').outerHTML=icon(done?'CircleCheck':guided?'Spline':'CircleDashed');
  }
  const routed=Object.values(model.routes).reduce((sum,r)=>sum+r.nets,0);
  $('count').textContent=routed+' / '+dataCount+' nets routed';
  $('progress').value=routed;
  $('component').hidden=!c;
  $('inspector').hidden=!!c;
  if (c) {
    $('chipTitle').textContent=c.ref+' · '+c.part.split('-')[0];
    $('chipX').value=c.x.toFixed(1);
    $('chipY').value=c.y.toFixed(1);
    $('angle').value=c.q;
    $('chipPart').textContent=c.pads.length+' pads · '+c.w+' × '+c.h+' mm';
  }
  const minimum=minimumWidth(selectedGroups());
  $('width').min=minimum;
  $('width').value=Math.max(g.width,minimum);
  $('width').title='3W minimum '+minimum.toFixed(2)+' mm · 50 mm maximum';
  $('widthValue').textContent=Number($('width').value).toFixed(2)+' mm';
  for (const b of $('layers').children) b.setAttribute('aria-pressed',Number(b.dataset.layer)===g.layer);
  $('route').innerHTML=worker ? icon('X')+'Cancel routing' : c ? icon('Cable')+'Select '+g.name.toLowerCase() :
    icon('Route')+(ui.keys.length>1?'Route '+ui.keys.length:result?'Reroute group':'Route group');
  $('route').classList.toggle('busy',!!worker);
  const count=model.groups.filter(group=>group.path.length).length;
  $('routeAll').disabled=!!worker || !count;
  $('routeAll').hidden=!!worker;
  $('routeAll').setAttribute('aria-label','Route All · '+count+' guided '+(count===1?'group':'groups'));
  $('adjustment').hidden=!result?.adjustment || !!c || !!worker;
  $('adjustment').textContent=result?.adjustment || '';
  $('ripup').hidden=!result || !!worker || !!c;
  $('details').hidden=!result || !!c || !!worker;
  const timing=selected.flatMap(r=>r.timing ?? []);
  const acc=commandStats(model.routes,selected);
  const signals=timing.concat(acc.buses);
  $('timing').hidden=!result || !signals.length || !!c || !!worker;
  if (signals.length) {
    const {limits}=model;
    const coupled=timing.filter(t=>t.enforced).map(t=>t.coupledPct);
    const paired=timing.filter(t=>t.pairOK).length;
    const total=timing.reduce((sum,t)=>sum+t.total,0);
    const matched=timing.reduce((sum,t)=>sum+t.matched,0);
    const row=(label,value,ok)=>'<div class="'+(ok?'pass':'warn')+'"><span>'+label+'</span><b>'+value+'</b></div>';
    const worst=key=>Math.max(...signals.map(t=>t[key]??0)).toFixed(2);
    $('timing').innerHTML=(total ? row('DQ / DQS · '+matched+'/'+total,worst('maxSkew')+' / '+limits.dq_dqs_mm+' mm',matched===total):'')
      +(acc.total ? row('Command / CK · '+acc.matched+'/'+acc.total,
        acc.worst.skew.toFixed(2)+' / '+limits.acc_ck_mm+' mm',acc.matched===acc.total):'')
      +(acc.unmeasured ? row('Command / CK','Clock unrouted',false):'')
      +(timing.length ? row('P / N · '+paired+'/'+timing.length,worst('pairSkew')+' / '+limits.pair_mm+' mm',paired===timing.length):'')
      +(coupled.length?row('Parallel coverage',Math.min(...coupled).toFixed(1)+'%',Math.min(...coupled)>=limits.min_coupled_pct):'')
      +(signals.every(t=>t.viaOK)?'':row('Via count','Check required',false))
      +(signals.every(t=>t.lengthOK)?'':row('Longest path',worst('longest')+' mm',false));
  }
  if (result) {
    $('details').innerHTML='<strong>'+result.nets+' nets</strong><span>'+result.length.toFixed(1)
      +' mm</span><span>'+result.vias+' vias</span><span>'+result.seconds.toFixed(2)+' s</span>';
  }
  $('drawAction').innerHTML=ui.tool==='draw'?icon('Check')+'Finish':icon('Spline')+'Draw path';
  $('drawAction').setAttribute('aria-pressed',ui.tool==='draw');
  for (const mode of ['select','pan','draw']) $(mode).setAttribute('aria-pressed',ui.tool===mode);
  redraw();
}

function stop() {
  if (worker) worker.terminate();
  clearTimeout(workerTimeout);
  worker=null;
  $('toast').hidden=true;
}

function remember(before) {
  history.push(before);
  if (history.length>48) history.shift();
  future.length=0;
}

function change(fn,routing=false) {
  stop();
  const before=record();
  fn();
  if (!routing) {
    delete model.benchmark;
    expand();
  }
  if (JSON.stringify(model)!==JSON.stringify(before.model)) remember(before);
  update();
}

function restore(from,to) {
  if (!from.length) return;
  stop();
  to.push(record());
  const before=from.pop();
  const resized=model.width!==before.model.width || model.height!==before.model.height;
  model=before.model;
  updateScenario();
  ui.multi=false;ui.continuePath=false;ui.tool='select';
  if (resized) fitLayout();
  ui.component=before.component;
  ui.selected=before.selected;
  ui.keys=before.keys;
  update();
}

function selectGroup(key,extend=false) {
  if (key !== ui.selected || extend) stop();
  if (extend) {
    if (ui.keys.includes(key)) {
      if (ui.keys.length>1) ui.keys=ui.keys.filter(k=>k!==key);
    } else ui.keys.push(key);
    ui.selected=ui.keys[0];
  } else {
    ui.selected=key;
    ui.keys=sharedKeys(model,key);
  }
  ui.component=null;
  ui.tool='select';
  update();
}

const extendSelection=e=>ui.multi || e.shiftKey || e.metaKey || e.ctrlKey;
$('multi').onclick=()=>{ui.multi=!ui.multi;ui.component=null;update();};
$('linkGroups').onclick=()=>change(()=>{
  const source=ui.keys.map(key=>model.groups.find(g=>g.key===key)).find(g=>g.path.length) ?? active();
  shareGuide(model,ui.keys,source);
  ui.multi=false;
});
$('unlinkGroups').onclick=()=>change(()=>{
  for (const group of selectedGroups()) group.shared=null;
  ui.keys=[ui.selected];ui.multi=false;
});
$('differential').onchange=e=>change(()=>{
  for (const group of pairGroups()) {
    group.differential=e.target.checked;
    delete model.routes[group.key];
  }
});
$('splitClock').onchange=e=>change(()=>{
  const clock=model.groups.find(g=>g.kind==='clock');
  clock.split=e.target.checked;
  delete model.routes[clock.key];
});

function updateScenario() {
  source=sources[model.scenario];
  const scenario=scenarios.find(s=>s.key===model.scenario);
  $('scenario').value=scenario.key;
  $('memory').textContent=scenario.memory;
  $('stackup').textContent='4L · '+model.stackup;
  $('aboutController').textContent=model.chips[0].part;
  $('aboutMemory').textContent=(model.chips.length-1)+' × '+model.chips[1].part;
  $('aboutStack').textContent=model.stackup;
  dataCount=model.groups.reduce((n,g)=>n+g.nets.length,0);
  const receivers=model.groups.reduce((n,g)=>n+g.nets.length*g.refs.length,0);
  $('progress').max=dataCount;
  $('aboutScope').textContent=dataCount+' IC nets, '+receivers+' paths';
  document.title='DDR Router · '+scenario.name;
  canvas.setAttribute('aria-label',scenario.name+' '+scenario.memory+' board');
  const url=new URL(location.href);
  url.searchParams.set('scenario',scenario.key);
  if (model.example) url.searchParams.set('example',model.example);
  else url.searchParams.delete('example');
  window.history.replaceState(null,'',url);
  $('groups').replaceChildren();
  $('groups').classList.toggle('dense',model.groups.length>8);
  for (const g of model.groups) {
    const b=document.createElement('button');
    b.dataset.key=g.key;
    b.style.setProperty('--wire',g.color);
    b.innerHTML='<span class="swatch"></span><span>'+g.name+'</span><span class="nets">'+g.nets.length+' nets</span>'+icon('CircleDashed');
    b.addEventListener('click',e=>selectGroup(g.key,extendSelection(e)));
    b.addEventListener('pointerenter',()=>{ui.hover=g.key;redraw();});
    b.addEventListener('pointerleave',()=>{ui.hover=null;redraw();});
    $('groups').append(b);
  }
}

function openScenario(key,example=null,rememberPrevious=true) {
  if (drag) return;
  stop();
  if (rememberPrevious) remember(record());
  source=sources[key];
  model=example?loadExample(source,example):initialBoard(source);
  const selected=example?.guides[0].keys[0]??'byte0';
  Object.assign(ui,{selected,keys:sharedKeys(model,selected),multi:false,component:null,
    showAll:example?.guides.length!==1,tool:'select',hover:null,continuePath:false,sketching:false});
  rangeStart=null;
  $('overlay').hidden=true;
  updateScenario();
  fitLayout();
  update();
  document.querySelector('aside').scrollTop=0;
}

function run(all=false) {
  if (drag) return;
  if (ui.tool==='draw') setTool('select');
  if (worker) {stop();update();toast('Routing cancelled');return;}
  if (ui.component && !all) {selectGroup(ui.selected);return;}
  if (all && !model.groups.some(group=>group.path.length)) return;
  const g=active();
  const job=new Worker(new URL('./worker.mjs',import.meta.url), {type:'module'});
  worker=job;
  const fail=msg=>{if (worker===job) {stop();update();toast(msg,6000);}};
  job.onerror=e=>fail(e.message || 'Could not load routing engine');
  job.onmessage=({data})=>{
    if (worker!==job) return;
    if (data.phase) {toast(data.phase+'…',0);return;}
    if (data.error) {fail(data.error);return;}
    if (data.batch) {
      const {routes,completed,total,failed,seconds}=data.batch;
      if (!completed) {fail('No complete groups · '+failed.join(', '));return;}
      change(()=>{
        model.routes=routes;ui.component=null;
        if (all && model.example)
          model.benchmark={seconds,inputs:inputs(model),routes:Object.keys(routes).length};
        else delete model.benchmark;
      },true);
      const summary=completed+' / '+total+' groups · '+seconds.toFixed(2)+' s';
      toast(summary+(failed.length?' · Unresolved: '+failed.join(', '):''),failed.length?8000:4000);
      return;
    }
    if (!data.result.ok) {fail(g.name+' · '+data.result.message);return;}
    change(()=>{
      model.routes[g.key]=data.result;
      delete model.benchmark;
    },true);
    toast(g.name+' · '+data.result.sinks+' paths · '+data.result.vias+' vias');
  };
  workerTimeout=setTimeout(()=>fail('Routing time limit reached'),all ? 180000 : 60000);
  job.postMessage({model,key:g.key,keys:ui.keys,all});
  toast('Starting router…',0);
  update();
}

function setTool(mode) {
  if (ui.continuePath && mode!=='draw') expand();
  ui.continuePath=false;
  if (mode==='draw') ui.component=null;
  ui.tool=mode;
  canvas.style.cursor=mode==='pan'?'grab':mode==='draw'?'crosshair':'default';
  update();
}

function setPlacement(position) {
  if (!chip()) return;
  change(()=>{
    if (!place(model,ui.component,position)) toast('Package overlap');
  });
}

function rotate(steps) {
  if (chip()) setPlacement({q:(chip().q+steps+4)%4});
}

function rotateDrag() {
  if (drag?.mode!=='chip' || !chip()) return;
  if (place(model,ui.component,{q:(chip().q+1)%4})) {
    drag.changed=true;
    canvas.style.cursor='grabbing';
    update();
  } else toast('Package overlap');
}

// A chorded mouse button emits mousedown without a second pointerdown.
canvas.addEventListener('mousedown',e=>{
  if (drag?.mode==='chip' && e.button===2) {
    e.preventDefault();
    drag.rightButton=true;
    rotateDrag();
  }
});

function loc(e) {
  const r=canvas.getBoundingClientRect();
  return {x:frame.x+(e.clientX-r.left-frame.tx)/frame.s,y:frame.y+(e.clientY-r.top-frame.ty)/frame.s};
}

function hit(point, e) {
  if (ui.tool==='pan' || e.button===1) return 'pan';
  if (ui.tool==='draw') return 'draw';
  const tol=e.pointerType==='touch'?20:11;
  const path=active().path;
  if (!ui.component && path.length) {
    const closest=path.map(p=>distance(p,point));
    const i=closest.indexOf(Math.min(...closest));
    if (closest[i]*frame.s<tol) return 'point'+i;
    for (let j=1;j<path.length;j++) {
      if (distance(point,project(point,path[j-1],path[j]))*frame.s<tol*.7) return 'insert'+j;
    }
  }
  for (const c of model.chips) {
    const [x0,y0,x1,y1]=bounds(c);
    if (point.x>=x0 && point.x<=x1 && point.y>=y0 && point.y<=y1) return c.ref;
  }
  return hitWire(canvas.getContext('2d'),frame,point,e.pointerType==='touch');
}

function onBoard(p) {
  return {x:snap(p.x),y:snap(p.y)};
}

function drawPoint(p) {
  const g=active();
  g.pinned=true;
  g.path.push(onBoard(p));
  delete model.routes[g.key];
}

canvas.addEventListener('pointerdown', e=>{
  if (e.button>1 || drag) return;
  canvas.focus({preventScroll:true});
  $('overlay').hidden=true;
  const p=loc(e), target=hit(p,e);
  if (!target) {
    ui.component=null;
    update();
    return;
  }
  canvas.setPointerCapture(e.pointerId);
  const start={id:e.pointerId,x:e.clientX,y:e.clientY,p,changed:false};
  if (target==='pan') {
    drag={...start,mode:'pan',view:{...view}};
  } else if (target==='draw') {
    stop();
    drag={...start,mode:'draw',before:record()};
    if (!ui.continuePath) active().path=[];
    if (!active().path.length || distance(p,active().path.at(-1))>.12) drawPoint(p);
    ui.sketching=true;
  } else if (target.startsWith('point') || target.startsWith('insert')) {
    stop();
    const index=Number(target.replace(/\D/g,''));
    drag={...start,mode:'point',index,before:record(),origin:active().path[index]};
    if (target.startsWith('insert')) {
      drag.origin=onBoard(p);
      active().path.splice(index,0,drag.origin);
      delete model.routes[ui.selected];
      drag.changed=true;
    }
  } else if (model.chips.some(c=>c.ref===target)) {
    stop();
    const before=record();
    ui.component=target;
    drag={...start,mode:'chip',origin:{x:chip().x,y:chip().y},before};
  } else {
    if (extendSelection(e)) {selectGroup(target,true);return;}
    if (!ui.keys.includes(target)) selectGroup(target);
    drag={...start,mode:'guide',origin:p,before:record()};
  }
  canvas.style.cursor='grabbing';
  update();
});

canvas.addEventListener('pointermove',e=>{
  const p=loc(e);
  $('coordinates').textContent='X '+p.x.toFixed(1)+'   Y '+p.y.toFixed(1);
  if (!drag) {
    const t=hit(p,e);
    if (ui.hover!==t) {ui.hover=t;redraw();}
    canvas.style.cursor=t==='draw'?'crosshair':t?'grab':'default';
    const text=t?.startsWith('point')?'Routing guide':model.groups.find(g=>g.key===t)?.name;
    $('overlay').hidden=!text || e.pointerType==='touch';
    if (!$('overlay').hidden) {
      $('overlay').textContent=text;
      $('overlay').style.left=clamp(e.offsetX+16,6,canvas.clientWidth-$('overlay').offsetWidth-6)+'px';
      $('overlay').style.top=clamp(e.offsetY-34,4,canvas.clientHeight-30)+'px';
    }
    return;
  }
  if (drag.id!==e.pointerId) return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if (!drag.changed && Math.hypot(dx,dy)<3) return;
  drag.changed=true;
  if (drag.mode==='pan') {
    view.x=drag.view.x+dx;view.y=drag.view.y+dy;
    redraw();return;
  }
  stop();
  if (drag.mode==='draw') {
    if (distance(p,active().path.at(-1))>.18 && active().path.length<3000) drawPoint(p);
    redraw();
    return;
  }
  const x=snap(drag.origin.x+dx/frame.s), y=snap(drag.origin.y+dy/frame.s);
  if (drag.mode==='chip') {
    if (!place(model,ui.component,{x,y})) canvas.style.cursor='not-allowed';
    else canvas.style.cursor='grabbing';
  } else {
    const g=active();
    if (drag.mode==='point') g.path[drag.index]=onBoard({x,y});
    else if (drag.before.model.groups.find(r=>r.key===g.key).path.length) g.path=drag.before.model.groups.find(r=>r.key===g.key).path.map(pt=>onBoard({x:pt.x+dx/frame.s,y:pt.y+dy/frame.s}));
    else g.path=[onBoard({x,y})];
    g.pinned=true;
    delete model.routes[g.key];
  }
  update();
});

function endDrag(e) {
  if (!drag || e.pointerId!==drag.id) return;
  if (e.type==='lostpointercapture' && drag.mode==='chip' && (e.buttons&1)) {
    canvas.setPointerCapture(e.pointerId);
    return;
  }
  if (drag.mode==='draw') {
    ui.sketching=false;
    if (drag.changed) {
      active().path=simplify(active().path);
      ui.tool='select';
      ui.continuePath=false;
    } else {
      ui.continuePath=true;
      drag.changed=true;
    }
  }
  if (drag.changed && drag.before) {
    if (e.type==='pointercancel') model=drag.before.model;
    else if (JSON.stringify(drag.before.model)!==JSON.stringify(model)) {
      if (drag.mode!=='chip') {syncGuide();ui.multi=false;}
      if (!ui.continuePath) expand();
      remember(drag.before);
    }
  }
  drag=null;
  canvas.style.cursor='default';
  update();
}
for (const type of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(type,endDrag);
canvas.onpointerleave=()=>{ui.hover=null;$('overlay').hidden=true;$('coordinates').textContent='';redraw();};
canvas.ondblclick=e=>{
  if (ui.tool==='draw') setTool('select');
  else if (chip() && hit(loc(e),e)===ui.component) rotate(1);
};
canvas.oncontextmenu=e=>{
  e.preventDefault();
  if (drag?.mode==='chip') {
    if (!drag.rightButton) rotateDrag();
    drag.rightButton=false;
    return;
  }
  if (drag) return;
  const target=hit(loc(e),e);
  if (target?.startsWith('point')) change(()=>{
    active().path.splice(Number(target.slice(5)),1);
    syncGuide();
  });
};
function zoom(mult,p=null) {
  const z=clamp(view.zoom*mult,.05,maxZoom());
  const d=frame.s*(z/view.zoom-1);
  view.x+=(p ? model.width/2-p.x : view.x/frame.s)*d;
  view.y+=(p ? model.height/2-p.y : view.y/frame.s)*d;
  view.zoom=z;
  update();
}
canvas.addEventListener('wheel',e=>{
  e.preventDefault();
  if (!drag) zoom(Math.exp(-e.deltaY*.0017),loc(e));
},{passive:false});
function fit() {resetView();update();}

$('plus').onclick=()=>zoom(1.25);
$('minus').onclick=()=>zoom(1/1.25);
$('fit').onclick=()=>{fitLayout(true);update();};
$('scale').onclick=fit;
$('undo').onclick=()=>restore(history,future);
$('redo').onclick=()=>restore(future,history);
$('reset').onclick=()=>openScenario(model.scenario);
$('route').onclick=()=>run();
$('routeAll').onclick=()=>run(true);
$('colorBy').onclick=()=>{ui.byLayer=!ui.byLayer;update();};
$('dimensions').onclick=()=>{
  $('boardWidth').value=model.width;
  $('boardHeight').value=model.height;
  $('outline').showModal();
};
$('closeOutline').onclick=()=>$('outline').close();
$('fitContents').onclick=()=>{
  change(()=>resizeBoard(model,{fit:true}));
  $('outline').close();
  fit();
};
$('outlineForm').onsubmit=e=>{
  e.preventDefault();
  const width=$('boardWidth').valueAsNumber,height=$('boardHeight').valueAsNumber;
  if (![width,height].every(n=>n>0 && Number.isSafeInteger(n*10))) {
    $('boardWidth').focus();
    return;
  }
  change(()=>resizeBoard(model,{width,height}));
  $('outline').close();
  fitLayout();
  update();
  if (width!==model.width || height!==model.height) toast('Outline expanded to fit contents');
};
$('ripup').onclick=()=>change(()=>{for (const key of ui.keys) delete model.routes[key];});
$('select').onclick=()=>setTool('select');
$('draw').onclick=$('drawAction').onclick=()=>setTool(ui.tool==='draw'?'select':'draw');
$('pan').onclick=()=>setTool('pan');
$('left').onclick=()=>rotate(-1);
$('right').onclick=()=>rotate(1);
$('visible').onclick=()=>{ui.showAll=!ui.showAll;update();};
$('guideReset').onclick=()=>change(()=>{
  const g=active();
  const defaults=initialBoard(source).groups.find(x=>x.key===g.key);
  Object.assign(g,{width:defaults.width,path:[],layer:-1});
  syncGuide();
});
$('closeChip').onclick=()=>selectGroup(ui.selected);
for (const axis of ['X','Y']) {
  const el=$('chip'+axis);
  el.onchange=()=>{
    if (Number.isFinite(el.valueAsNumber)) setPlacement({[axis.toLowerCase()]:el.valueAsNumber});
    else update();
  };
}
$('angle').onchange=()=>setPlacement({q:Number($('angle').value)});
$('width').oninput=e=>{
  stop();
  rangeStart??=record();
  active().width=Number(e.target.value);
  syncGuide();
  update();
};
$('width').onchange=()=>{if(rangeStart) {expand();remember(rangeStart);}rangeStart=null;update();};
for (const button of $('layers').children) {
  button.onclick=()=>{
    if (active().layer===Number(button.dataset.layer)) return;
    change(()=>{active().layer=Number(button.dataset.layer);syncGuide();});
  };
}
$('info').onclick=()=>$('about').showModal();
$('closeInfo').onclick=()=>$('about').close();
function menu(open) {
  $('exports').hidden=!open;
  $('export').setAttribute('aria-expanded',open);
}
$('export').onclick=()=>menu($('exports').hidden);
document.addEventListener('click',e=>{
  if (!e.target.closest('#export')) menu(false);
  $('tooltip').hidden=true;
});
function download(blob,name) {
  if(!blob) return;
  const a=document.createElement('a');
  const url=URL.createObjectURL(blob);
  a.download=(model.example??model.scenario)+'.'+name;
  a.href=url;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$('save').onclick=()=>download(new Blob([JSON.stringify(layoutJSON(model),null,2)],{type:'application/json'}),'json');
$('snapshot').onclick=()=>canvas.toBlob(blob=>download(blob,'png'));
document.addEventListener('keydown',e=>{
  if (document.querySelector('dialog[open]') || drag || ['INPUT','SELECT'].includes(e.target.tagName)) return;
  const key=e.key.toLowerCase();
  if ((e.metaKey||e.ctrlKey) && key==='z') {
    e.preventDefault();
    if (e.shiftKey) restore(future,history);
    else restore(history,future);
  } else if (e.metaKey||e.ctrlKey||e.altKey) return;
  else if (key==='escape') {stop();menu(false);ui.component=null;setTool('select');}
  else if (key==='r') rotate(e.shiftKey?-1:1);
  else if (key==='f') {if (e.shiftKey) fit();else $('fit').click();}
  else if (key==='d') setTool('draw');
  else if (key==='v') setTool('select');
  else if (key==='h') setTool('pan');
  else if (key==='enter' && e.target===canvas) run();
  else if (key.startsWith('arrow') && e.target===canvas) {
    e.preventDefault();
    const p=chip() || active().path.at(-1);
    if (!p) return;
    const step=e.shiftKey?1:.1;
    const dx=(key==='arrowright')-(key==='arrowleft'),dy=(key==='arrowdown')-(key==='arrowup');
    const x=snap(p.x+step*dx),y=snap(p.y+step*dy);
    if (chip()) setPlacement({x,y});
    else change(()=>{
      active().path[active().path.length-1]=onBoard({x,y});
      syncGuide();
    });
  }
});
for (const b of document.querySelectorAll('button[aria-label]')) {
  b.addEventListener('pointerenter',e=>{
    if (e.pointerType==='touch' || drag) return;
    const t=$('tooltip'), r=b.getBoundingClientRect();
    t.textContent=b.getAttribute('aria-label');
    t.hidden=false;
    t.style.left=clamp(r.left+r.width/2-t.offsetWidth/2,6,window.innerWidth-t.offsetWidth-6)+'px';
    t.style.top=(r.bottom+40<innerHeight ? r.bottom+6 : r.top-37)+'px';
  });
  b.addEventListener('pointerleave',()=>$('tooltip').hidden=true);
}

setupCatalog(sources,openScenario,()=>run(true));
const query=new URLSearchParams(location.search);
const example=examples.find(e=>e.id===query.get('example'));
const start=scenarios.find(s=>s.key===query.get('scenario'));
openScenario(example?.scenario??start?.key??'zynq',example,false);
new ResizeObserver(redraw).observe(canvas);
