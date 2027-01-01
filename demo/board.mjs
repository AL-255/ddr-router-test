// Model coordinates are millimetres from the upper left, clockwise on screen.
export const colors = ['#b8fa6b', '#41dfc9', '#5fbcff', '#bc99ff', '#ffbb58', '#ff7c64', '#ff82c4',
                       '#f8e875', '#ff9e52', '#85e1ff', '#ff81af'];
export const layerColors = ['#ff796e', '#69baff'];
export const viaColor = '#ffdb87';
// One 3W channel per signal, using the Zynq board's 0.14 mm trace width.
export function minimumWidth(groups) {
  const count=new Set(groups.flatMap(g=>g.nets)).size;
  return Math.round(100*3*.14*count)/100;
}
export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
export const snap = v => Math.round(v * 10) / 10;
export const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

// Parametric clipping keeps long diagonals and point obstacles on their
// original centerlines. Both the renderer and solver use bounded windows.
export function clipLine(x,y,u,v,[left,top,right,bottom]) {
  if (Math.max(x,u)<left || Math.min(x,u)>right ||
      Math.max(y,v)<top || Math.min(y,v)>bottom) return null;
  let lo=0,hi=1;
  const dx=u-x,dy=v-y;
  if (dx) {
    lo=Math.max(lo,((dx>0 ? left : right)-x)/dx);
    hi=Math.min(hi,((dx>0 ? right : left)-x)/dx);
  }
  if (dy) {
    lo=Math.max(lo,((dy>0 ? top : bottom)-y)/dy);
    hi=Math.min(hi,((dy>0 ? bottom : top)-y)/dy);
  }
  return lo>hi ? null : [lo ? x+lo*dx : x,lo ? y+lo*dy : y,
                          hi<1 ? x+hi*dx : u,hi<1 ? y+hi*dy : v];
}

export function size(c) {
  return c.q % 2 ? [c.h, c.w] : [c.w, c.h];
}

export function bounds(c) {
  const [w, h] = size(c);
  return [c.x - w/2, c.y - h/2, c.x + w/2, c.y + h/2];
}

export function place(model, ref, position) {
  const chip = { ...model.chips.find(c => c.ref === ref), ...position };
  const [w, h] = size(chip);
  chip.x = snap(chip.x);
  chip.y = snap(chip.y);
  if (!Number.isSafeInteger(chip.x*10) || !Number.isSafeInteger(chip.y*10)) return false;
  for (const c of model.chips) {
    if (c.ref === ref) continue;
    const [ow, oh] = size(c);
    if (Math.abs(c.x-chip.x) < (w+ow)/2 + 0.19 && Math.abs(c.y-chip.y) < (h+oh)/2 + 0.19) return false;
  }
  const current = model.chips.find(c => c.ref === ref);
  if (current.x === chip.x && current.y === chip.y && current.q === chip.q) return true;
  Object.assign(current, chip);
  // Every chip is an obstacle for every net, even those terminating elsewhere.
  model.routes = {};
  return true;
}

export function occupied(model, groups=model.groups, includeRoutes=true) {
  let left=Infinity, top=Infinity, right=-Infinity, bottom=-Infinity;
  const add=(x,y,r=0)=>{
    left=Math.min(left,x-r);
    top=Math.min(top,y-r);
    right=Math.max(right,x+r);
    bottom=Math.max(bottom,y+r);
  };
  for (const c of model.chips) {
    const [x,y,u,v]=bounds(c);
    add(x,y);
    add(u,v);
  }
  for (const g of groups) {
    const radius=Math.max(g.width, g.nets.length*.26)/2;
    for (const p of g.path) add(p.x,p.y,radius);
  }
  if (includeRoutes) {
    for (const route of Object.values(model.routes)) {
      for (const path of route.paths) for (const [x,y] of path.points) add(x,y);
    }
  }
  return [left,top,right,bottom];
}

// Keep every translation on the router grid, including saved copper and vias.
export function translate(model, dx, dy) {
  if (!dx && !dy) return;
  const move=p=>{p.x=snap(p.x+dx); p.y=snap(p.y+dy);};
  model.chips.forEach(move);
  for (const g of model.groups) g.path.forEach(move);
  for (const r of Object.values(model.routes)) {
    for (const path of r.paths) for (const p of path.points) {
      p[0]=Math.round((p[0]+dx)*1e6)/1e6;
      p[1]=Math.round((p[1]+dy)*1e6)/1e6;
    }
  }
}

export function resizeBoard(model, {width=model.width,height=model.height,fit=false}={}) {
  const [x,y,u,v]=occupied(model);
  const floor=n=>Math.floor(n*10+1e-7)/10;
  const ceil=n=>-floor(-n);
  const left=floor(x-.5), top=floor(y-.5), right=ceil(u+.5), bottom=ceil(v+.5);
  const dx=fit ? -left : Math.max(0,-left);
  const dy=fit ? -top : Math.max(0,-top);
  const w=snap((fit ? right : Math.max(width,right))+dx);
  const h=snap((fit ? bottom : Math.max(height,bottom))+dy);
  if (![w,h].every(n=>n>0 && Number.isSafeInteger(n*10))) throw Error('Invalid board dimensions');
  const changed=w!==model.width || h!==model.height || dx!==0 || dy!==0;
  translate(model,dx,dy);
  model.width=w;
  model.height=h;
  return changed;
}

export function pads(chip) {
  return chip.pads.map(([number, a, b, diameter, net]) => {
    const x = [a, -b, -a, b][chip.q];
    const y = [b, a, -b, -a][chip.q];
    return { x:snap(chip.x+x), y:snap(chip.y+y), number, diameter, net, ref:chip.ref };
  });
}

export function pinMap(model) {
  const pins = {};
  for (const c of model.chips) {
    for (const p of pads(c)) {
      if (p.net) (pins[p.net] ??= []).push(p);
    }
  }
  return pins;
}

function average(points) {
  return { x:points.reduce((s,p) => s+p.x, 0) / points.length,
           y:points.reduce((s,p) => s+p.y, 0) / points.length };
}

export function centers(group, pins) {
  return [average(group.nets.map(n=>pins[n][0])),
          ...group.refs.map(ref=>average(group.nets.flatMap(n=>pins[n].filter(p=>p.ref===ref))))];
}

export function bundleGroup(groups) {
  if (groups.length===1) return groups[0];
  return {...groups[0], name:groups.length+' linked groups',
    refs:[...new Set(groups.flatMap(g=>g.refs))],
    members:groups.map(g=>g.key),
    nets:groups.flatMap(g=>g.nets),
    byteNets:groups.filter(g=>g.kind==='byte').flatMap(g=>g.nets),
    kind:groups.some(g=>g.kind==='byte') ? 'byte' : 'bus'};
}

export function initialBoard(data) {
  const model = { ...structuredClone(data), routes:{} };
  for (const [i,g] of model.groups.entries()) {
    g.color = colors[i];
    g.width = minimumWidth([g]);
    g.layer = -1;
    g.differential = g.kind === 'clock';
    if (g.kind==='clock') g.split=false;
    g.shared = null;
    g.pinned = false;
    g.path = [];
  }
  return model;
}

export function sharedKeys(model,key) {
  const group=model.groups.find(g=>g.key===key);
  return group.shared ? model.groups.filter(g=>g.shared===group.shared).map(g=>g.key) : [key];
}

export function shareGuide(model,keys,source) {
  const selected=new Set(keys);
  const width=Math.max(minimumWidth(model.groups.filter(g=>selected.has(g.key))),source.width);
  const id=keys.length>1 ? keys.slice().sort().join('+') : null;
  for (const group of model.groups) {
    if (!selected.has(group.key)) continue;
    group.shared=id;
    group.path=structuredClone(source.path);
    group.width=width;
    group.layer=source.layer;
    group.pinned=group.path.length>0;
    delete model.routes[group.key];
  }
  const other=model.groups.filter(g=>g.shared && !selected.has(g.key));
  const remaining=new Map(other.map(g=>[g.shared,sharedKeys(model,g.key)]));
  for (const group of other) {
    const linked=remaining.get(group.shared);
    group.shared=linked.length===1 ? null : linked.sort().join('+');
  }
}

export function guidePoints(group,pins) {
  const [first,...receivers]=centers(group,pins);
  const path=group.path.slice();
  if (!path.length) return {first,path,receivers};
  const last=average(receivers);
  const cost=(a,b)=>distance(first,a)+distance(last,b);
  if (cost(path[0],path.at(-1))>cost(path.at(-1),path[0])) path.reverse();
  return {first,path,receivers};
}

export function checkpoints(group,pins) {
  const {path}=guidePoints(group,pins);
  if (!path.length) return [];
  const length=path.reduce((sum,p,i)=>i?sum+distance(p,path[i-1]):0,0);
  // Sample long strokes more coarsely without losing their endpoints.
  const spacing=Math.max(1.8,length/512);
  const stops=[];
  for (let i=1;i<path.length;++i) {
    const a=path[i-1], b=path[i];
    const n=Math.ceil(distance(a,b)/spacing);
    for (let j=0;j<n;++j) {
      stops.push({x:snap(a.x+(b.x-a.x)*j/n),y:snap(a.y+(b.y-a.y)*j/n)});
    }
  }
  stops.push(path.at(-1));
  if (stops.length<=1024) return stops;
  return Array.from({length:1024},(_,i)=>stops[Math.round(i*(stops.length-1)/1023)]);
}

export function corridors(group, pins) {
  if (group.path.length) {
    const {first,path,receivers}=guidePoints(group,pins);
    const extend=(a,b)=>{
      const n=Math.min(128,Math.ceil(distance(a,b)/Math.max(group.width*.6,1.2)));
      return Array.from({length:n},(_,i)=>({x:a.x+(b.x-a.x)*i/n,y:a.y+(b.y-a.y)*i/n}));
    };
    const pts=[...extend(first,path[0]),...checkpoints(group,pins),
      ...receivers.flatMap(p=>extend(p,path.at(-1)))];
    return pts.map(({x,y})=>
      [x-group.width/2,y-group.width/2,x+group.width/2,y+group.width/2].map(snap));
  }
  return [];
}

export function layoutJSON(model) {
  const {width, height, stackup, chips, groups, routes} = model;
  const pins = pinMap(model);
  return {
    format:'ddr-router-demo-1', scenario:model.scenario, example:model.example ?? null,
    stackup, board_mm:[width,height],
    scope:'IC paths only. Top-left origin, clockwise display angles. Preview without KiCad or SI checks.',
    chips:chips.map(({ref,part,x,y,q}) => ({ref,part,at_mm:[x,y],rotation_deg:((4-q)%4)*90})),
    groups:groups.map(({key,nets,path,width,layer,shared,differential,split}) => ({
      key,nets,path,width,layer,shared,differential,split,
    })),
    guides:groups.flatMap(g => corridors(g,pins).map(bounds_mm => ({
      nets:g.nets, bounds_mm, layer:['F.Cu','B.Cu'][g.layer] ?? null, penalty:guidePenalty(g),
    }))),
    routes,
  };
}

export function guidePenalty(g) {
  return g.pinned ? 23 : 8;
}

// Point projection is also used for hit testing and freehand simplification.
export function project(p,a,b) {
  const dx=b.x-a.x,dy=b.y-a.y;
  const t=clamp(((p.x-a.x)*dx+(p.y-a.y)*dy)/(dx*dx+dy*dy||1),0,1);
  return {x:a.x+t*dx,y:a.y+t*dy};
}

export function simplify(points,tolerance=.23) {
  if (points.length<3) return points.slice();
  const keep=new Set([0,points.length-1]), todo=[[0,points.length-1]];
  while(todo.length) {
    const [a,b]=todo.pop();
    let split=-1,worst=tolerance;
    for(let i=a+1;i<b;i++) {
      const error=distance(points[i],project(points[i],points[a],points[b]));
      if (error>worst) {split=i;worst=error;}
    }
    if (split>=0) {keep.add(split);todo.push([a,split],[split,b]);}
  }
  return points.filter((_,i)=>keep.has(i));
}
