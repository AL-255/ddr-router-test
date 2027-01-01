import { bounds, clipLine, guidePoints, layerColors, viaColor, pads, pinMap, size } from './board.mjs';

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

// Canvas paths are stored as floats by several browsers. Subtract a nearby
// origin in double precision first, and never tessellate offscreen dashes.
export function viewport(model,view,w,h) {
  const {s,left,top}=frame(model,view,w,h);
  const x=Math.floor((w/2-left)/s),y=Math.floor((h/2-top)/s);
  const tx=left+x*s,ty=top+y*s;
  const pad=18/s;
  const box=[-tx/s-pad,-ty/s-pad,(w-tx)/s+pad,(h-ty)/s+pad];
  const contains=(a,b)=>a>=box[0] && a<=box[2] && b>=box[1] && b<=box[3];
  const line=(a,b,u,v)=>clipLine(a-x,b-y,u-x,v-y,box);
  const path=(points,padding=0)=>{
    const area=padding ? box.map((v,i)=>v+(i<2?-padding:padding)) : box;
    const result=new Path2D();
    let end;
    for (let i=1;i<points.length;i++) {
      const a=points[i-1],b=points[i];
      const part=clipLine(a.x-x,a.y-y,b.x-x,b.y-y,area);
      if (!part) {end=null;continue;}
      if (!end || part[0]!==end[2] || part[1]!==end[3]) result.moveTo(part[0],part[1]);
      result.lineTo(part[2],part[3]);
      end=part;
    }
    return result;
  };
  return {x,y,tx,ty,s,left,top,box,contains,line,path};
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

function background(ctx,model,w,h,window) {
  const {s,left,top,x:ox,y:oy,tx,ty}=window;
  ctx.fillStyle='#111314';
  ctx.fillRect(0,0,w,h);
  let grid=s;
  while (grid<12) grid*=2;
  while (grid>25) grid/=2;
  ctx.fillStyle='#303334';
  for (let i=left%grid; i<w; i+=grid)
    for (let j=top%grid; j<h; j+=grid) ctx.fillRect(i,j,1.25,1.25);
  ctx.save();
  ctx.translate(tx,ty);
  ctx.scale(s,s);
  const W=model.width, H=model.height;
  ctx.lineJoin='round';
  ctx.lineCap='round';
  ctx.shadowColor='#0007';
  ctx.shadowBlur=16;
  ctx.shadowOffsetY=6;
  const xMin=Math.max(-ox,(-tx-64)/s),xMax=Math.min(W-ox,(w-tx+64)/s);
  const yMin=Math.max(-oy,(-ty-64)/s),yMax=Math.min(H-oy,(h-ty+64)/s);
  const bw=xMax-xMin,bh=yMax-yMin;
  if (bw<=0 || bh<=0) {ctx.restore();return;}
  rect(ctx,xMin,yMin,bw,bh,0.35,'#12372f');
  ctx.shadowColor='transparent';
  rect(ctx,xMin,yMin,bw,bh,0.35,null,'#679683',1.35/s);
  rect(ctx,xMin+.24,yMin+.24,bw-.48,bh-.48,.2,null,'#204c40',1/s);
  const marks = new Path2D();
  // Bound the grid by the viewport even when a large outline is zoomed in.
  const step=Math.max(1,2**Math.ceil(Math.log2(5/s)));
  const interval=s*step<10 ? 10*step : 5*step;
  const x0=Math.max(0,Math.floor(-left/(step*s))*step);
  const y0=Math.max(0,Math.floor(-top/(step*s))*step);
  const x1=Math.min(W,(w-left)/s+step), y1=Math.min(H,(h-top)/s+step);
  for (let x=Math.max(step,x0);x<x1-.5;x+=step) {
    for (let y=Math.max(step,y0);y<y1-.5;y+=step) {
      const a=x-ox,b=y-oy;
      if (!(x%(5*step) || y%(5*step))) {
        marks.moveTo(a-.16*step,b); marks.lineTo(a+.16*step,b);
        marks.moveTo(a,b-.16*step); marks.lineTo(a,b+.16*step);
      } else {
        marks.moveTo(a,b); marks.lineTo(a+.02*step,b);
      }
    }
  }
  stroke(ctx,marks,'#75a894',1/s,.42);
  ctx.font='10px ui-monospace, monospace';
  ctx.fillStyle='#818b89';
  ctx.restore();
  ctx.save();
  ctx.font='10px ui-monospace, monospace';
  ctx.fillStyle='#88918e';
  ctx.textAlign='center';
  ctx.textBaseline='middle';
  const ticks=new Path2D();
  const bottom=ty+(H-oy)*s;
  const labelSpacing=interval*Math.ceil((8*String(Math.floor(x1)).length+6)/(interval*s));
  for (let x=x0;bottom<h && x<=x1;x+=step) {
    const px=tx+(x-ox)*s;
    ticks.moveTo(px,bottom+3);
    ticks.lineTo(px,bottom+(x%interval ? 5 : 8));
    if (x%labelSpacing===0) ctx.fillText(x,px,bottom+17);
  }
  ctx.textAlign='right';
  for (let y=y0;left>0 && y<=y1;y+=step) {
    const py=ty+(y-oy)*s;
    ticks.moveTo(left-3,py); ticks.lineTo(left+(y%interval ? -5 : -8),py);
    if (y%interval===0 && (w>=520 || y>=10)) ctx.fillText(y,left-11,py);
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
  const label= c.ref==='U1' ? c.part.split('-')[0] : 'DDR3L';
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
function bundle(group, pins, viewport) {
  return group.nets.flatMap(net => {
    const [start,...ends]=pins[net];
    return ends.map(end=>viewport.path([start,end]));
  });
}

const viaRadius=.185, drillRadius=.105;

// Join all branches of a net that share a color before stroking them.
// Group mode includes the annulus in the same stroke as both traces.
export function copperPaths(paths, view, byLayer=true) {
  const layers=new Map(), holes=[];
  const width=Math.max(.115,1.2/view.s);
  function trace(net,z) {
    const layer=byLayer ? z : 0;
    if (!layers.has(layer)) layers.set(layer,new Map());
    const traces=layers.get(layer);
    if (!traces.has(net)) traces.set(net,new Path2D());
    return traces.get(net);
  }
  for (const {net,points} of paths) {
    let end=null;
    for (let i=1;i<points.length;++i) {
      const [x,y,z]=points[i-1], [u,v,t]=points[i];
      if (z!==t) {
        const a=x-view.x,b=y-view.y;
        if (view.contains(a,b)) {
          holes.push({x:a,y:b});
          if (!byLayer) {
            const path=trace(net,z);
            const r=Math.max(0,viaRadius-width/2);
            path.moveTo(a+r,b);
            path.arc(a,b,r,0,2*Math.PI);
          }
        }
        end=null;
        continue;
      }
      const line=view.line(x,y,u,v);
      if (!line) {end=null;continue;}
      const p=trace(net,z);
      if (!end || end[2]!==line[0] || end[3]!==line[1]) p.moveTo(line[0],line[1]);
      p.lineTo(line[2],line[3]);
      end=line;
    }
  }
  return {layers,holes,width};
}

export function copper(ctx, route, group, selected, view, hit, byLayer) {
  const {layers,holes,width}=copperPaths(route.paths,view,byLayer);
  // In layer mode the via has a distinct color. Keep its outline underneath
  // both layers so it only shows around the exposed edge of the annulus.
  if (byLayer) for (const {x,y} of holes) circle(ctx,x,y,viaRadius+.05,'#0a1b16');
  for (const [z,traces] of layers) {
    const color=byLayer ? layerColors[z] : group.color;
    for (const path of traces.values()) {
      stroke(ctx,path,'#0a1b16',.2,.85);
      stroke(ctx,path,color,width,selected ? 1:.84);
      hit.push({path,key:group.key});
    }
  }
  for (const {x,y} of holes) {
    if (byLayer) circle(ctx,x,y,viaRadius,viaColor);
    circle(ctx,x,y,drillRadius,'#14211c');
  }
}

export function paint(canvas,model,view,ui) {
  const ctx=canvas.getContext('2d');
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=window.devicePixelRatio||1;
  const fw=Math.round(w*dpr),fh=Math.round(h*dpr);
  if (canvas.width!==fw || canvas.height!==fh) { canvas.width=fw;canvas.height=fh; }
  const visible=viewport(model,view,w,h);
  const {s,tx,ty,x:ox,y:oy,box}=visible;
  const pins=pinMap(model);
  const hit=[];
  const nets=new Map(model.groups.flatMap(g=>g.nets.map(n=>[n,g])));
  ctx.setTransform(dpr,0,0,dpr,0,0);
  background(ctx,model,w,h,visible);
  ctx.save();
  ctx.translate(tx,ty);
  ctx.scale(s,s);
  ctx.lineJoin='round';
  ctx.lineCap='round';
  const chips=model.chips.map(c=>({...c,x:c.x-ox,y:c.y-oy})).filter(c=>{
    const [l,t,r,b]=bounds(c);
    return r>=box[0] && l<=box[2] && b>=box[1] && t<=box[3];
  });
  for (const c of chips) drawChip(ctx,c,nets,ui,s);

  const active=model.groups.find(g=>g.key===ui.selected);
  const groups=model.groups.filter(g=>g!==active && (ui.showAll || ui.keys.includes(g.key))).concat(active);
  const drawnGuides=new Set();
  const hasCopper=Object.keys(model.routes).length>0;
  for (const g of groups) {
    const selected=ui.keys.includes(g.key) && !ui.component;
    const focus=ui.hover===g.key;
    if ((selected || g.pinned) && g.path.length) {
      const {first,path,receivers}=guidePoints(g,pins);
      const routes=[[first,path[0]], ...receivers.map(end=>[path.at(-1),end])];
      if (!g.shared || !drawnGuides.has(g.shared)) routes.push(path);
      drawnGuides.add(g.shared);
      ctx.save();
      const left=Math.max(-ox,box[0]),top=Math.max(-oy,box[1]);
      const right=Math.min(model.width-ox,box[2]),bottom=Math.min(model.height-oy,box[3]);
      ctx.beginPath();
      ctx.rect(left,top,Math.max(0,right-left),Math.max(0,bottom-top));
      ctx.clip();
      for (const route of routes) {
        const spine=visible.path(route,g.width/2);
        stroke(ctx,spine,g.color,g.width,selected ? .11 : .03);
        stroke(ctx,spine,g.color,1.8/s,selected?.95:.55,[6/s,5/s]);
      }
      ctx.restore();
    }
    const r=model.routes[g.key];
    if (r) {
      copper(ctx,r,g,selected,visible,hit,ui.byLayer);
    } else {
      for (const path of bundle(g,pins,visible)) {
        stroke(ctx,path,g.color,Math.max((selected||focus) ? 1.22/s:.87/s,.052),
          selected||focus ? .94 : hasCopper ? .17 : .62);
        hit.push({path,key:g.key});
      }
    }
  }
  for (const c of chips) chipLabel(ctx,c,s,ui);
  if (!ui.component && active.path.length) {
    const line=visible.path(active.path);
    stroke(ctx,line,'#0c2318',3/s,.86);
    stroke(ctx,line,active.color,1.8/s,1,[6/s,4/s]);
    const controls=ui.sketching ? [active.path[0],active.path.at(-1)] : active.path;
    for (const [i,p] of controls.entries()) {
      const end=i===0 || i===controls.length-1;
      if (!visible.contains(p.x-ox,p.y-oy)) continue;
      circle(ctx,p.x-ox,p.y-oy,(end?6:4)/s,'#11221c',active.color,1.8/s);
      if(end) circle(ctx,p.x-ox,p.y-oy,2/s,active.color);
    }
  }
  ctx.restore();
  return {...visible,hit};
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
      if (ctx.isPointInStroke(r.path,point.x-geometry.x,point.y-geometry.y)) {
        target=r.key;
        break outer;
      }
    }
  }
  ctx.restore();
  return target;
}
