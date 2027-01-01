import { scenarios, examples, loadExample, inputs, reproduces, totals } from './scenarios.mjs';
import { reference } from './reference.mjs';
import { bounds, guidePoints, pinMap } from './board.mjs';

const $=id=>document.getElementById(id);
const originals=new Map();
const percent=t=>(100*t.hits/t.checkpoints).toFixed(1)+'%';
const match=t=>t.matched===t.data && t.pairs===t.pairCount && !t.overLength && !t.viaIssues &&
  t.commands===t.commandMatched && !t.commandMissing;
const label=t=>t.overLength?'Length limit':t.viaIssues?'Via limit':match(t)?'Lengths matched':'Skew limit';

function thumbnail(canvas,model) {
  const ctx=canvas.getContext('2d');
  canvas.width=192;canvas.height=112;
  const s=Math.min(188/model.width,108/model.height);
  ctx.translate(96-model.width*s/2,56-model.height*s/2);
  ctx.scale(s,s);
  ctx.fillStyle='#133e35';
  ctx.fillRect(0,0,model.width,model.height);
  const pins=pinMap(model);
  for (const c of model.chips) {
    const [x,y,u,v]=bounds(c);
    ctx.fillStyle='#242b2b';
    ctx.strokeStyle='#8ca99e';ctx.lineWidth=1.5/s;
    ctx.fillRect(x,y,u-x,v-y);ctx.strokeRect(x,y,u-x,v-y);
  }
  for (const g of model.groups.filter(g=>g.path.length)) {
    const {first,path,receivers}=guidePoints(g,pins);
    ctx.beginPath();
    ctx.moveTo(first.x,first.y);
    for (const p of path) ctx.lineTo(p.x,p.y);
    for (const p of receivers) {
      ctx.moveTo(path.at(-1).x,path.at(-1).y);ctx.lineTo(p.x,p.y);
    }
    ctx.strokeStyle=g.color;ctx.lineWidth=2.4/s;ctx.stroke();
  }
}

export function setupCatalog(sources,open,route) {
  for (const scenario of scenarios) {
    $('scenario').add(new Option(scenario.name,scenario.key));
    const title=document.createElement('h3');
    title.textContent=scenario.name+' · '+scenario.memory;
    $('exampleList').append(title);
    for (const e of examples.filter(x=>x.scenario===scenario.key)) {
      const target=reference[e.id];
      const button=document.createElement('button');
      button.dataset.example=e.id;
      button.innerHTML='<canvas aria-hidden="true"></canvas><span><b>'+e.name+'</b><small>'+
        target.nets+' nets · '+target.sinks+' paths · '+target.seconds.toFixed(2)+' s</small></span>'+
        '<small class="'+(match(target)?'good':'warn')+'">'+label(target)+'</small>';
      const template=loadExample(sources[e.scenario],e);
      originals.set(e.id,inputs(template));
      thumbnail(button.querySelector('canvas'),template);
      button.onclick=()=>{$('catalog').close();open(e.scenario,e);};
      $('exampleList').append(button);
    }
  }
  $('scenario').onchange=()=>open($('scenario').value);
  $('examples').onclick=()=>$('catalog').showModal();
  $('closeCatalog').onclick=()=>$('catalog').close();
  $('closeReport').onclick=()=>$('report').close();
  $('runExample').onclick=()=>{$('report').close();route();};
  $('compare').onclick=()=>$('report').showModal();
  $('reloadExample').onclick=()=>{
    const e=examples.find(e=>e.id===$('exampleRow').dataset.example);
    open(e.scenario,e);
  };
}

const rows=[
  ['Groups',t=>t.groups],['Connected nets',t=>t.nets],['Receiver paths',t=>t.sinks],
  ['Vias',t=>t.vias],['Guide coverage',percent],
  ['DQ / DQS',t=>t.data?t.matched+' / '+t.data:'N/A',t=>t.matched<t.data],
  ['Command / CK',t=>t.commands?t.commandMatched+' / '+t.commands:t.commandMissing?'Missing CK':'N/A',
    t=>t.commandMatched<t.commands || t.commandMissing],
  ['Pair skew checks',t=>t.pairs+' / '+t.pairCount,t=>t.pairs<t.pairCount],
  ['Worst DQ skew',t=>t.data?t.maxSkew.toFixed(3)+' mm':'N/A'],
  ['Worst P / N skew',t=>t.pairSkew.toFixed(3)+' mm'],
  ['Worst command skew',t=>t.commands?t.commandSkew.toFixed(3)+' mm':'N/A'],
  ['Longest path',t=>t.longest.toFixed(2)+' mm',t=>t.overLength],
  ['Groups over via limit',t=>t.viaIssues,t=>t.viaIssues],
  ['Elapsed',t=>t.seconds.toFixed(2)+' s'],
];

export function updateExample(model,busy) {
  const example=examples.find(e=>e.id===model.example);
  $('exampleRow').hidden=!example;
  $('routeAll').classList.toggle('primary',!!example);
  if (!example) return;
  $('exampleRow').dataset.example=example.id;
  const current=inputs(model);
  const same=current===originals.get(example.id);
  const target=reference[example.id];
  const run=model.benchmark;
  const actual=run && run.inputs===current && run.routes===Object.keys(model.routes).length
    ? totals(model.routes,run.seconds) : null;
  const reproduced=actual && same && reproduces(target,actual);
  const status=busy?'Routing':!same?'Edited':!actual?'Ready':reproduced?'Reproduced':'Changed';
  $('exampleName').textContent=example.name;
  $('exampleStatus').textContent=status;
  $('exampleStatus').className=actual && reproduced && match(actual)?'good':actual && same?'warn':'';
  $('compare').title=label(actual??target);
  $('reportTitle').textContent=example.name;
  $('compareState').textContent=[status,label(actual??target)].join(' · ');
  $('compareState').className=match(actual??target)?'good':'warn';
  $('metrics').innerHTML=rows.map(([key,field,warn])=>'<tr><th>'+key+'</th>'+
    [target,actual].map(v=>'<td class="'+(v&&warn?.(v)?'warn':'')+'">'+(v?field(v):'–')+'</td>').join('')+
    '</tr>').join('');
  $('runExample').disabled=busy || !model.groups.some(g=>g.path.length);
}
