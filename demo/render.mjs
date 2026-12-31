import { bounds, guidePoints, layerColors, viaColor, pads, pinMap, size } from './board.mjs';

export function frame(model, view, w, h) {
  const side = w < 520 ? 19 : 52;
  const space = w < 520 ? 80 : 116;
  const s = Math.min(Math.max(1,w-2*side)/model.width,Math.max(1,h-space)/model.height) * view.zoom;
  const left = (w-model.width*s)/2 + view.x;
  const top = (h-model.height*s)/2 + view.y + (w<520 ? 14 : 16);
  return {s,left,top};
}

function polyline(points) {
  const path = new Path2D();
  for (const p of points) path.lineTo(p.x,p.y);
  return path;
}

function stroke(ctx, path, color, width, alpha=1, dash=[]) {
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.stroke(path);
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;
}

function circle(ctx,x,y,r,fill,outline=null,width=0.05) {
  ctx.beginPath();
  ctx.arc(x,y,r,0,Math.PI*2);
  ctx.fillStyle=fill;
  ctx.fill();
  if (outline) {
    ctx.strokeStyle=outline;
    ctx.lineWidth=width;
    ctx.stroke();
  }
}

function rect(ctx,x,y,w,h,r,fill,border=null,lineWidth=0.07) {
  const p = new Path2D();
  p.roundRect(x,y,w,h,r);
  if (fill) { ctx.fillStyle=fill; ctx.fill(p); }
  if (border) stroke(ctx,p,border,lineWidth);
}

function background(ctx,model,s,w,h,left,top) {
  ctx.fillStyle='#111314';
  ctx.fillRect(0,0,w,h);
  let grid=s;
  while (grid<12) grid*=2;
  while (grid>25) grid/=2;
  ctx.fillStyle='#303334';
  for (let i=left%grid; i<w; i+=grid)
    for (let j=top%grid; j<h; j+=grid) ctx.fillRect(i,j,1.25,1.25);
  ctx.save();
  ctx.translate(left,top);
  ctx.scale(s,s);
  const W=model.width, H=model.height;
  ctx.lineJoin='round';
  ctx.lineCap='round';
  ctx.shadowColor='#0007';
  ctx.shadowBlur=16;
  ctx.shadowOffsetY=6;
  rect(ctx,0,0,W,H,0.35,'#12372f');
  ctx.shadowColor='transparent';
  rect(ctx,0,0,W,H,0.35,null,'#679683',1.35/s);
  rect(ctx,.24,.24,W-.48,H-.48,.2,null,'#204c40',1/s);
  const marks = new Path2D();
  // Bound the grid by the viewport even when a large outline is zoomed in.
  const step=Math.max(1,2**Math.ceil(Math.log2(5/s)));
  const interval=s*step<10 ? 10*step : 5*step;
  const x0=Math.max(0,Math.floor(-left/(step*s))*step);
  const y0=Math.max(0,Math.floor(-top/(step*s))*step);
  const x1=Math.min(W,(w-left)/s+step), y1=Math.min(H,(h-top)/s+step);
  for (let x=Math.max(step,x0);x<x1-.5;x+=step) {
    for (let y=Math.max(step,y0);y<y1-.5;y+=step) {
      if (!(x%(5*step) || y%(5*step))) {
        marks.moveTo(x-.16*step,y); marks.lineTo(x+.16*step,y);
        marks.moveTo(x,y-.16*step); marks.lineTo(x,y+.16*step);
      } else {
        marks.moveTo(x,y); marks.lineTo(x+.02,y);
      }
    }
  }
  stroke(ctx,marks,'#75a894',1/s,.42);
  ctx.font='10px ui-monospace, monospace';
  ctx.fillStyle='#818b89';
  ctx.restore();
  ctx.save();
  ctx.translate(left,top);
  ctx.font='10px ui-monospace, monospace';
  ctx.fillStyle='#88918e';
  ctx.textAlign='center';
  ctx.textBaseline='middle';
  const ticks=new Path2D();
  for (let x=x0;x<=x1;x+=step) {
    ticks.moveTo(x*s,H*s+3);
    ticks.lineTo(x*s,H*s+(x%interval ? 5 : 8));
    if (x%interval===0) ctx.fillText(x,x*s,H*s+17);
  }
  ctx.textAlign='right';
  for (let y=y0;y<=y1;y+=step) {
    ticks.moveTo(-3,y*s); ticks.lineTo(y%interval ? -5 : -8,y*s);
    if (y%interval===0 && (w>=520 || y>=10)) ctx.fillText(y,-11,y*s);
  }
  stroke(ctx,ticks,'#535c59',1);
  ctx.restore();
}

function drawChip(ctx,c,nets,ui,s) {
  const [x0,y0,x1,y1]=bounds(c);
  const [w,h]=size(c);
  const selected = ui.component===c.ref;
  const hover = ui.hover===c.ref;
  const ink = selected ? '#b8fa6b' : hover ? '#ecffee' : '#94c4af';
  const gap=0.19;
  rect(ctx,x0,y0,w,h,.16,null,ink,(selected ? 2 : 1.15)/s);
  rect(ctx,x0+gap,y0+gap,w-2*gap,h-2*gap,.18,'#111818','#0e2520',.08);
  rect(ctx,x0+.36,y0+.36,w-.72,h-.72,.12,'#202527','#3c4544',.055);
  // Pin-one marker and bright corner registration lines follow the package.
  ctx.save();
  ctx.translate(c.x,c.y);
  ctx.rotate(c.q*Math.PI/2);
  const x=-c.w/2,y=-c.h/2;
  const mark=polyline([{x:x+.49,y:y+.49},{x:x+1.22,y:y+.49},{x:x+.49,y:y+1.22}]);
  ctx.fillStyle='#eff2d9'; ctx.fill(mark);
  ctx.restore();
  for (const p of pads(c)) {
    const group=nets.get(p.net);
    const color=group ? group.color : '#a4976d';
    const active = group && (ui.keys.includes(group.key) || ui.hover===group.key);
    circle(ctx,p.x,p.y,p.diameter*.56,'#0f1718');
    ctx.globalAlpha=group ? (active ? 1 : .87) : .64;
    circle(ctx,p.x,p.y,p.diameter*.44,color);
    ctx.globalAlpha=1;
    if (active) circle(ctx,p.x,p.y,p.diameter*.26,'#fbffde');
  }
}

function chipLabel(ctx,c,s,ui) {
  const label= c.ref==='U1' ? 'XC7Z020' : 'DDR3L';
  const fs=Math.max(.76,Math.min(1.22,14/s));
  const lx=c.x, ly=c.y;
  const tagW=(label.length+3)*.59*fs + .84;
  rect(ctx,lx-tagW/2,ly-.78*fs,tagW,fs*1.56,.13,'#15191a','#495250',.046);
  ctx.font='600 '+fs+'px ui-monospace, monospace';
  ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillStyle='#eef5ef';
  ctx.fillText(c.ref+' '+label,lx,ly);
  if (ui.component===c.ref) {
    const [x0,y0,x1,y1]=bounds(c);
    for (const x of [x0,x1]) for (const y of [y0,y1])
      rect(ctx,x-3/s,y-3/s,6/s,6/s,.02,'#b8fa6b');
  }
}

// Each ratsnest hint has exactly two points. The editable guide is a
// separate overlay, so it never changes the displayed pad connectivity.
function bundle(group, pins) {
  return group.nets.flatMap(net => {
    const [start,...ends]=pins[net];
    return ends.map(end=>polyline([start,end]));
  });
}

function copper(ctx, route, group, selected, scale, hit, byLayer) {
  const holes=[];
  for (const path of route.paths) {
    for (let i=1;i<path.points.length;++i) {
      const [x,y,z]=path.points[i-1], [u,v,t]=path.points[i];
      if (z!==t) { holes.push({x,y});continue; }
      const p=polyline([{x,y},{x:u,y:v}]);
      stroke(ctx,p,'#0a1b16',.2, .85);
      const color=byLayer ? layerColors[z] : group.color;
      const opacity=(z && !byLayer ? .65:1)*(selected ? 1:.84);
      stroke(ctx,p,color,Math.max(.115,1.2/scale),opacity);
      hit.push({path:p,key:group.key});
    }
  }
  for (const v of holes) {
    circle(ctx,v.x,v.y,.21,byLayer ? viaColor : group.color,'#101d1a',.05);
    circle(ctx,v.x,v.y,.105,'#14211c');
  }
}

export function paint(canvas,model,view,ui) {
  const ctx=canvas.getContext('2d');
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
  const fw=Math.round(w*dpr),fh=Math.round(h*dpr);
  if (canvas.width!==fw || canvas.height!==fh) { canvas.width=fw;canvas.height=fh; }
  const {s,left,top}=frame(model,view,w,h);
  const pins=pinMap(model);
  const hit=[];
  const nets=new Map(model.groups.flatMap(g=>g.nets.map(n=>[n,g])));
  ctx.setTransform(dpr,0,0,dpr,0,0);
  background(ctx,model,s,w,h,left,top);
  ctx.save();
  ctx.translate(left,top);
  ctx.scale(s,s);
  ctx.lineJoin='round';
  ctx.lineCap='round';
  for (const c of model.chips) drawChip(ctx,c,nets,ui,s);

  const active=model.groups.find(g=>g.key===ui.selected);
  const groups=model.groups.filter(g=>g!==active && (ui.showAll || ui.keys.includes(g.key))).concat(active);
  const drawnGuides=new Set();
  for (const g of groups) {
    const selected=ui.keys.includes(g.key) && !ui.component;
    const focus=ui.hover===g.key;
    if ((selected || g.pinned) && g.path.length) {
      const {first,path,receivers}=guidePoints(g,pins);
      const routes=[[first,path[0]], ...receivers.map(end=>[path.at(-1),end])];
      if (!g.shared || !drawnGuides.has(g.shared)) routes.push(path);
      drawnGuides.add(g.shared);
      for (const route of routes) {
        const spine=polyline(route);
        stroke(ctx,spine,g.color,g.width,selected?.13:.06);
        stroke(ctx,spine,g.color,1.8/s,selected?.95:.55,[6/s,5/s]);
      }
    }
    const r=model.routes[g.key];
    if (r) {
      copper(ctx,r,g,selected,s,hit,ui.byLayer);
    } else {
      for (const path of bundle(g,pins)) {
        stroke(ctx,path,g.color,Math.max((selected||focus) ? 1.22/s:.87/s,.052),
          selected||focus ? .94 : .62);
        hit.push({path,key:g.key});
      }
    }
  }
  for (const c of model.chips) chipLabel(ctx,c,s,ui);
  if (!ui.component && active.path.length) {
    stroke(ctx,polyline(active.path),'#0c2318',3/s,.86);
    stroke(ctx,polyline(active.path),active.color,1.8/s,1,[6/s,4/s]);
    const controls=ui.sketching ? [active.path[0],active.path.at(-1)] : active.path;
    for (const [i,p] of controls.entries()) {
      const end=i===0 || i===controls.length-1;
      circle(ctx,p.x,p.y,(end?6:4)/s,'#11221c',active.color,1.8/s);
      if(end) circle(ctx,p.x,p.y,2/s,active.color);
    }
  }
  ctx.restore();
  return {s,left,top,hit};
}

export function hitWire(ctx,geometry,point,touch) {
  ctx.save();
  ctx.resetTransform();
  ctx.lineCap='round';
  ctx.lineJoin='round';
  const widths=touch ? [5,12,24] : [3,7,13];
  let target=null;
  outer: for (const width of widths) {
    ctx.lineWidth=width/geometry.s;
    for (let i=geometry.hit.length-1;i>=0;i--) {
      const r=geometry.hit[i];
      if (ctx.isPointInStroke(r.path,point.x,point.y)) {
        target=r.key;
        break outer;
      }
    }
  }
  ctx.restore();
  return target;
}
