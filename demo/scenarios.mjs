import { initialBoard, minimumWidth, place, resizeBoard, shareGuide } from './board.mjs';
import { layouts } from './layouts.mjs';
import { commandStats } from './lengths.mjs';

export const scenarios=[
  {key:'zynq',name:'Zynq-7020',memory:'DDR3L x32'},
  {key:'kintex',name:'Kintex-7 325T',memory:'DDR3L x64'},
];

const bytes=n=>Array.from({length:n},(_,i)=>'byte'+i);
const points=(keys,values,width)=>keys.map((key,i)=>({
  keys:[key],path:[values[i]],width,
}));
const zynqBytes=[27,22,13,8].map(y=>[26,y]);
const zynqBus=[18.5,16.2].map(y=>[26,y]);
const kintexBytes=[[33.5,34.6],[33.6,38.8],[46.2,34.4],[46.2,38.9],
                   [61.9,34.1],[63.2,38.2],[74.7,35.4],[75,35.7]];

// These are editable input fixtures. No copper is stored in the catalog.
export const examples=[
  {id:'matched',scenario:'zynq',name:'Split clock · all groups',
    guides:[...points(bytes(4),zynqBytes,17),...points(['address','control'],zynqBus,24),
      {keys:['clock'],path:[[26,15.8],[28,15.8],[28,17.9],[31,17.9],[31,15.8],[34,15.8]],width:2,split:true}]},
  ...layouts.map(layout=>({
    id:layout.name,scenario:'zynq',name:layout.name==='tall'?'Tall loop':'Winding guide',
    outline:[layout.width,layout.height],positions:layout.positions,
    guides:[{keys:bytes(4),path:layout.path}],
  })),
  {id:'seven',scenario:'zynq',name:'Narrow guides · all groups',
    guides:points([...bytes(4),'address','control','clock'],[...zynqBytes,...zynqBus,[26,14.9]])},
  {id:'row',scenario:'kintex',name:'Four memories · all groups',
    guides:[...points(bytes(8),kintexBytes,22),...points(['address','control'],[[54,33],[54,33]],20),
      {keys:['clock'],path:[[56.9,36],[59.9,36],[59.9,33],[56.9,33]],width:1}]},
  {id:'bank',scenario:'kintex',name:'Eight bytes · wide guides',
    guides:points(bytes(8),kintexBytes,19)},
  {id:'eight',scenario:'kintex',name:'Eight bytes · narrow guides',
    guides:points(bytes(8),kintexBytes)},
  {id:'clock',scenario:'kintex',name:'Four-receiver clock',
    guides:[{keys:['clock'],path:[[55,33],[15,33]],width:1.2}]},
];

export function loadExample(source,example) {
  if (source.scenario!==example.scenario) throw Error('Wrong scenario for example');
  const model=initialBoard(source);
  if (example.outline) [model.width,model.height]=example.outline;
  for (const [ref,x,y] of example.positions ?? []) {
    if (!place(model,ref,{x,y})) throw Error('Invalid example placement for '+ref);
  }
  for (const {keys,path,width,layer=-1,split} of example.guides) {
    const group=model.groups.filter(g=>keys.includes(g.key));
    if (keys.length!==group.length) throw Error('Unknown example group');
    shareGuide(model,keys,{path:path.map(([x,y])=>({x,y})),width:width??minimumWidth(group),layer});
    if (split) group.find(g=>g.kind==='clock').split=true;
  }
  // Hand-drawn layouts include the editor's auto-expansion step. A soft
  // guide on an existing KiCad placement can extend past its fixed edge.
  if (example.outline) resizeBoard(model);
  model.example=example.id;
  return model;
}

export function inputs(model) {
  return JSON.stringify([model.scenario,model.width,model.height,
    model.chips.map(c=>[c.ref,c.x,c.y,c.q]),
    model.groups.map(g=>[g.key,g.shared,g.path,g.layer,g.width,g.differential,g.split])]);
}

export function totals(routes,seconds) {
  const all=Object.values(routes),timing=all.flatMap(r=>r.timing);
  const acc=commandStats(routes);
  const signals=timing.concat(acc.buses);
  const sum=(rows,key)=>rows.reduce((n,row)=>n+row[key],0);
  const guides=all.flatMap(r=>r.guide?[r.guide]:[]);
  const peak=key=>Number(Math.max(0,...timing.map(t=>t[key])).toFixed(3));
  return {
    groups:all.length,nets:sum(all,'nets'),sinks:sum(all,'sinks'),vias:sum(all,'vias'),
    matched:sum(timing,'matched'),data:sum(timing,'total'),
    pairs:timing.filter(t=>t.pairOK).length,pairCount:timing.length,
    hits:sum(guides,'hits'),checkpoints:sum(guides,'total'),
    commands:acc.total,commandMatched:acc.matched,commandMissing:acc.unmeasured,
    commandSkew:Number((acc.worst?.skew ?? 0).toFixed(3)),
    maxSkew:peak('maxSkew'),pairSkew:peak('pairSkew'),
    longest:Number(Math.max(0,...signals.map(t=>t.longest)).toFixed(3)),
    overLength:signals.filter(t=>!t.lengthOK).length,viaIssues:signals.filter(t=>!t.viaOK).length,
    seconds:Number(seconds.toFixed(2)),
  };
}

export function reproduces(target,actual) {
  return Object.keys(target).every(k=>k==='seconds' || actual[k]===target[k]);
}
