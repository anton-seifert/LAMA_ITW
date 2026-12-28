const CURVE_ALGORITHMS=[
  {id:'raw',label:'Rohkurve'},
  {id:'baseCircle',label:'Kreis um Base'},
  {id:'offsetCircle',label:'Versetzter Kreisbogen'},
  {id:'spline',label:'Kubischer PCHIP-Spline'},
  {id:'adaptive',label:'Adaptiver PCHIP · Extremstützen'},
  {id:'enclosing',label:'Einhüllender Kreis'},
  {id:'bezier',label:'Bézier · zwei innere Handles'}
];
const HULL_DEFAULTS=Object.freeze({innerAlgorithm:'spline',outerAlgorithm:'adaptive',
  supportCount:4,smoothing:0,adaptiveTolerance:0,pad:9,fixTop:true,fixBottom:true});
const CURVE_L=Number(DATA.length_mm);
function curveFinite(v){return Number.isFinite(v)}
function angleRadians(i){return (i+.5)*Math.PI/180}
function curvePoint(i,d){const a=angleRadians(i);return [d*Math.sin(a),d*Math.cos(a)]}
function contiguousCurveRuns(polar,key){
  const runs=[];let active=[];
  for(let i=0;i<90;i++){
    if(polar.n[i]>0&&curveFinite(polar[key][i]))active.push(i);
    else if(active.length){runs.push(active);active=[]}
  }
  if(active.length)runs.push(active);
  return runs;
}
function chosenSupportIndices(run,interior){
  if(run.length<2)return run.slice();
  const want=Math.min(run.length,Math.max(2,Number(interior)+2));
  if(want===2)return [run[0],run[run.length-1]];
  const out=[],seen=new Set();
  for(let k=0;k<want;k++){
    const ix=run[Math.round(k*(run.length-1)/(want-1))];
    if(!seen.has(ix)){out.push(ix);seen.add(ix)}
  }
  if(out[0]!==run[0])out.unshift(run[0]);
  if(out[out.length-1]!==run[run.length-1])out.push(run[run.length-1]);
  return out;
}
function softValue(run,values,index,strength,interior){
  if(strength<=0||index===run[0]||index===run[run.length-1])return values[index];
  const spacing=Math.max(1,(run.length-1)/(Math.max(1,Number(interior))+1));
  const radius=Math.max(1,Math.min(12,Math.round(spacing*.45)));
  let sum=0,weight=0;
  for(let j=Math.max(run[0],index-radius);j<=Math.min(run[run.length-1],index+radius);j++){
    const w=radius+1-Math.abs(j-index);sum+=values[j]*w;weight+=w;
  }
  return values[index]*(1-strength)+(sum/Math.max(weight,1))*strength;
}
function pchipSlopes(x,y){
  const n=x.length,slope=new Array(n).fill(0);
  if(n<2)return slope;
  const h=[],delta=[];
  for(let i=0;i<n-1;i++){h.push(x[i+1]-x[i]);delta.push((y[i+1]-y[i])/h[i])}
  if(n===2)return [delta[0],delta[0]];
  for(let i=1;i<n-1;i++){
    if(delta[i-1]===0||delta[i]===0||Math.sign(delta[i-1])!==Math.sign(delta[i]))slope[i]=0;
    else{
      const w1=2*h[i]+h[i-1],w2=h[i]+2*h[i-1];
      slope[i]=(w1+w2)/(w1/delta[i-1]+w2/delta[i]);
    }
  }
  const end=(h0,h1,d0,d1)=>{
    let v=((2*h0+h1)*d0-h0*d1)/(h0+h1);
    if(Math.sign(v)!==Math.sign(d0))v=0;
    else if(Math.sign(d0)!==Math.sign(d1)&&Math.abs(v)>Math.abs(3*d0))v=3*d0;
    return v;
  };
  slope[0]=end(h[0],h[1],delta[0],delta[1]);
  slope[n-1]=end(h[n-2],h[n-3],delta[n-2],delta[n-3]);
  return slope;
}
function pchipValue(x,y,m,q){
  if(x.length<2)return y[0];
  let k=0;while(k<x.length-2&&q>x[k+1])k++;
  const h=x[k+1]-x[k],t=(q-x[k])/h,t2=t*t,t3=t2*t;
  return (2*t3-3*t2+1)*y[k]+(t3-2*t2+t)*h*m[k]+
    (-2*t3+3*t2)*y[k+1]+(t3-t2)*h*m[k+1];
}
function solveLinear3(a,b){
  const m=a.map((row,i)=>row.slice().concat([b[i]]));
  for(let c=0;c<3;c++){
    let pivot=c;for(let r=c+1;r<3;r++)if(Math.abs(m[r][c])>Math.abs(m[pivot][c]))pivot=r;
    if(Math.abs(m[pivot][c])<1e-12)return null;
    [m[c],m[pivot]]=[m[pivot],m[c]];
    const div=m[c][c];for(let j=c;j<4;j++)m[c][j]/=div;
    for(let r=0;r<3;r++)if(r!==c){const f=m[r][c];for(let j=c;j<4;j++)m[r][j]-=f*m[c][j]}
  }
  return m.map(row=>row[3]);
}
function fitCircle(points,enclose){
  if(!points.length)return null;
  let cr=0,cz=0,rad=0,rmse=0;
  if(enclose){
    rad=Math.max(...points.map(p=>Math.hypot(p[0],p[1])));
    rmse=Math.sqrt(points.reduce((sum,p)=>sum+(rad-Math.hypot(p[0],p[1]))**2,0)/points.length);
  }else{
    const ata=[[0,0,0],[0,0,0],[0,0,0]],atb=[0,0,0];
    for(const p of points){
      const row=[p[0],p[1],1],target=-(p[0]*p[0]+p[1]*p[1]);
      for(let i=0;i<3;i++){atb[i]+=row[i]*target;for(let j=0;j<3;j++)ata[i][j]+=row[i]*row[j]}
    }
    const coef=solveLinear3(ata,atb);
    if(coef){cr=-coef[0]/2;cz=-coef[1]/2;rad=Math.sqrt(Math.max(0,cr*cr+cz*cz-coef[2]))}
    else rad=points.reduce((sum,p)=>sum+Math.hypot(p[0],p[1]),0)/points.length;
    rad=Math.max(rad,Math.hypot(cr,cz)+1e-4);
    rmse=Math.sqrt(points.reduce((sum,p)=>sum+(Math.hypot(p[0]-cr,p[1]-cz)-rad)**2,0)/points.length);
  }
  return {cr,cz,rad,rmse,enclosing:Boolean(enclose)};
}
function circleRay(model,index){
  const a=angleRadians(index),er=Math.sin(a),ez=Math.cos(a);
  const dot=model.cr*er+model.cz*ez;
  const disc=Math.max(0,model.rad*model.rad-model.cr*model.cr-model.cz*model.cz+dot*dot);
  return Math.max(0,dot+Math.sqrt(disc));
}
function fitRunSpline(run,values,interior,strength,boundaries={}){
  const supportIndices=chosenSupportIndices(run,interior),knots=[];
  for(const i of supportIndices)knots.push({x:i,value:softValue(run,values,i,strength,interior),index:i});
  if(boundaries.start)knots.push({x:-.5,value:boundaries.start.value,index:-.5,endpoint:'top'});
  if(boundaries.end)knots.push({x:89.5,value:boundaries.end.value,index:89.5,endpoint:'bottom'});
  knots.sort((a,b)=>a.x-b.x);
  const x=knots.map(k=>k.x),y=knots.map(k=>k.value),slopes=pchipSlopes(x,y),out=[];
  for(const i of run)out.push([i,pchipValue(x,y,slopes,i)]);
  return {out,supports:knots.map(k=>({index:k.index,value:k.value,endpoint:k.endpoint}))};
}
function fitRunBezier(run,values,strength,boundaries={}){
  if(run.length<2&&!boundaries.start&&!boundaries.end)return {out:run.map(i=>[i,values[i]]),supports:[]};
  const first=run[0],last=run[run.length-1];
  const x0=boundaries.start?-0.5:first,x3=boundaries.end?89.5:last;
  const d0=boundaries.start?boundaries.start.value:values[first];
  const d3=boundaries.end?boundaries.end.value:values[last];
  let a11=0,a12=0,a22=0,b1=0,b2=0;
  const samples=run.map(i=>({i,d:softValue(run,values,i,strength,2)}));
  for(const s of samples){
    const t=(s.i-x0)/(x3-x0),u=1-t,bA=3*u*u*t,bB=3*u*t*t;
    const fixed=u*u*u*d0+t*t*t*d3,target=s.d-fixed;
    a11+=bA*bA;a12+=bA*bB;a22+=bB*bB;b1+=bA*target;b2+=bB*target;
  }
  const det=a11*a22-a12*a12;
  let c1=d0+(d3-d0)/3,c2=d0+2*(d3-d0)/3;
  if(Math.abs(det)>1e-10){c1=(b1*a22-b2*a12)/det;c2=(a11*b2-a12*b1)/det}
  const low=Math.min(...samples.map(s=>s.d)),high=Math.max(...samples.map(s=>s.d));
  c1=Math.max(low,Math.min(high,c1));c2=Math.max(low,Math.min(high,c2));
  const out=run.map(i=>{
    const t=(i-x0)/(x3-x0),u=1-t;
    return [i,u*u*u*d0+3*u*u*t*c1+3*u*t*t*c2+t*t*t*d3];
  });
  return {out,supports:[{index:x0+(x3-x0)/3,value:c1,handle:true},{index:x0+2*(x3-x0)/3,value:c2,handle:true}]};
}
function fitRunAdaptive(run,values,interior,tolerance,boundaries={},direction='outer'){
  const chosen=new Set([run[0],run[run.length-1]]);
  const makeKnots=()=>{
    const knots=Array.from(chosen).sort((a,b)=>a-b).map(i=>({x:i,value:values[i],index:i,adaptive:i!==run[0]&&i!==run[run.length-1]}));
    if(boundaries.start)knots.push({x:-.5,value:boundaries.start.value,index:-.5,endpoint:'top'});
    if(boundaries.end)knots.push({x:89.5,value:boundaries.end.value,index:89.5,endpoint:'bottom'});
    knots.sort((a,b)=>a.x-b.x);return knots;
  };
  let knots=makeKnots(),added=0,maxMiss=Infinity;
  while(added<Math.max(0,Number(interior)||0)){
    const x=knots.map(k=>k.x),y=knots.map(k=>k.value),slopes=pchipSlopes(x,y);
    let best=-1,bestMiss=0;
    for(const i of run){if(chosen.has(i))continue;const prediction=pchipValue(x,y,slopes,i);
      const miss=direction==='inner'?prediction-values[i]:values[i]-prediction;
      if(miss>bestMiss){bestMiss=miss;best=i}
    }
    maxMiss=bestMiss;
    if(best<0||bestMiss<=tolerance)break;
    chosen.add(best);added++;knots=makeKnots();
  }
  const x=knots.map(k=>k.x),y=knots.map(k=>k.value),slopes=pchipSlopes(x,y);
  const out=run.map(i=>[i,pchipValue(x,y,slopes,i)]);
  maxMiss=0;
  for(const i of run)if(!chosen.has(i)){
    const miss=direction==='inner'?pchipValue(x,y,slopes,i)-values[i]:values[i]-pchipValue(x,y,slopes,i);
    maxMiss=Math.max(maxMiss,miss);
  }
  return {out,supports:knots.map(k=>({index:k.index,value:k.value,endpoint:k.endpoint,adaptive:k.adaptive})),maxMiss:Math.max(0,maxMiss)};
}
function fitOneContour(polar,key,algorithm,opts){
  const curve=new Array(90).fill(NaN),supports=[],points=[];
  for(let i=0;i<90;i++)if(polar.n[i]>0&&curveFinite(polar[key][i])){
    const d=polar[key][i],a=angleRadians(i);points.push([d*Math.sin(a),d*Math.cos(a),i,d]);
  }
  if(!points.length)return {curve,supports,meta:{rmse:0,empty:true}};
  const runs=contiguousCurveRuns(polar,key);
  let meta={rmse:0};
  if(algorithm==='raw'){
    for(const run of runs)for(const i of run)curve[i]=polar[key][i];
    return {curve,supports:[],meta};
  }
  if(algorithm==='baseCircle'){
    const d=points.map(p=>p[3]),radius=d.reduce((a,b)=>a+b,0)/d.length;
    const rmse=Math.sqrt(d.reduce((a,v)=>a+(v-radius)*(v-radius),0)/d.length);
    for(const run of runs)for(const i of run)curve[i]=radius;
    return {curve,supports:[],meta:{rmse,cr:0,cz:0,rad:radius}};
  }
  if(algorithm==='offsetCircle'||algorithm==='enclosing'){
    let model;
    if(algorithm==='enclosing'&&key==='lo'){
      const radius=Math.min(...points.map(p=>p[3]));
      const rmse=Math.sqrt(points.reduce((sum,p)=>sum+(p[3]-radius)*(p[3]-radius),0)/points.length);
      model={cr:0,cz:0,rad:radius,rmse,enclosing:true,mode:'inner-supported'};
    }else model=fitCircle(points,algorithm==='enclosing');
    meta=model||{rmse:0,empty:true};
    if(model)for(const run of runs)for(const i of run)curve[i]=circleRay(model,i);
    return {curve,supports:[],meta};
  }
  const boundaryRadius=key==='hi'&&opts.fixBottom?selectedBottomRadius(polar):null;
  const useFitAnchors=key==='hi'&&['spline','adaptive','bezier'].includes(algorithm);
  let worstAdaptiveMiss=0;
  for(let runIndex=0;runIndex<runs.length;runIndex++){
    const run=runs[runIndex];
    const boundaries={};
    if(useFitAnchors&&runIndex===0&&opts.fixTop)boundaries.start={value:CURVE_L};
    if(useFitAnchors&&runIndex===runs.length-1&&boundaryRadius!==null)boundaries.end={value:boundaryRadius};
    let fit;
    if(algorithm==='spline')fit=fitRunSpline(run,polar[key],opts.supportCount,opts.smoothing,boundaries);
    else if(algorithm==='adaptive')fit=fitRunAdaptive(run,polar[key],opts.supportCount,opts.adaptiveTolerance||0,boundaries,key==='lo'?'inner':'outer');
    else fit=fitRunBezier(run,polar[key],opts.smoothing,boundaries);
    for(const pair of fit.out)curve[pair[0]]=pair[1];
    supports.push(...fit.supports);
    if(Number.isFinite(fit.maxMiss))worstAdaptiveMiss=Math.max(worstAdaptiveMiss,fit.maxMiss);
  }
  const residual=[];
  for(let i=0;i<90;i++)if(polar.n[i]>0&&curveFinite(curve[i]))residual.push(curve[i]-polar[key][i]);
  meta={rmse:residual.length?Math.sqrt(residual.reduce((a,v)=>a+v*v,0)/residual.length):0,
        supportCount:supports.length,maxAdaptiveMiss:worstAdaptiveMiss};
  return {curve,supports,meta};
}
function selectedBottomRadius(polar){
  let best=-Infinity;
  for(let i=0;i<90;i++)if(polar.n[i]>0&&curveFinite(polar.hi[i])){
    const a=angleRadians(i),r=polar.hi[i]*Math.sin(a),z=polar.hi[i]*Math.cos(a);
    if(z<=20)best=Math.max(best,r);
  }
  if(best===-Infinity)return null;
  return best;
}
function addOuterAnchorsPosthoc(curve,polar,opts,anchors){
  const valid=[];for(let i=0;i<90;i++)if(curveFinite(curve[i]))valid.push(i);
  if(!valid.length)return;
  if(opts.fixTop){
    curve[0]=CURVE_L;
    anchors.top={r:0,z:CURVE_L,index:-.5,mode:'posthoc'};
  }
  if(opts.fixBottom){
    const radius=selectedBottomRadius(polar);
    if(radius!==null){
      curve[89]=radius;
      anchors.bottom={r:radius,z:0,index:89.5,mode:'posthoc'};
    }
  }
}
function calculateHull(polar,opts){
  const options=Object.assign({},HULL_DEFAULTS,opts||{});
  options.smoothing=Number(options.smoothing);
  const innerFit=fitOneContour(polar,'lo',options.innerAlgorithm,options);
  const outerFit=fitOneContour(polar,'hi',options.outerAlgorithm,options);
  const inner=innerFit.curve.slice(),outer=outerFit.curve.slice(),anchors={};
  const fitAnchors=['spline','adaptive','bezier'].includes(options.outerAlgorithm);
  if(polar.n.some(n=>n>0)){
    if(options.fixTop)anchors.top={r:0,z:CURVE_L,index:-.5,mode:fitAnchors?'fit':'posthoc'};
    const bottom=options.fixBottom?selectedBottomRadius(polar):null;
    if(bottom!==null)anchors.bottom={r:bottom,z:0,index:89.5,mode:fitAnchors?'fit':'posthoc'};
    if(!fitAnchors)addOuterAnchorsPosthoc(outer,polar,options,anchors);
  }
  const pad=Math.max(0,Number(options.pad)||0);
  let maxDistance=0;const crossedBins=new Set();
  for(let i=0;i<90;i++){
    if(curveFinite(inner[i]))inner[i]=Math.max(0,Math.min(CURVE_L,inner[i]-pad));
    if(curveFinite(outer[i]))outer[i]=Math.max(0,Math.min(CURVE_L,outer[i]+pad));
    if(curveFinite(inner[i]))maxDistance=Math.max(maxDistance,inner[i]);
    if(curveFinite(outer[i]))maxDistance=Math.max(maxDistance,outer[i]);
    if(curveFinite(inner[i])&&curveFinite(outer[i])&&inner[i]>outer[i]){
      const mid=(inner[i]+outer[i])/2;inner[i]=mid;outer[i]=mid;crossedBins.add(i);
    }
  }
  if(anchors.top&&anchors.top.mode==='posthoc')outer[0]=CURVE_L;
  if(anchors.bottom&&anchors.bottom.mode==='posthoc')outer[89]=Math.min(CURVE_L,anchors.bottom.r);
  maxDistance=0;
  for(let i=0;i<90;i++){
    if(curveFinite(inner[i])&&curveFinite(outer[i])&&inner[i]>outer[i]){inner[i]=outer[i];crossedBins.add(i)}
    if(curveFinite(inner[i]))maxDistance=Math.max(maxDistance,inner[i]);
    if(curveFinite(outer[i]))maxDistance=Math.max(maxDistance,outer[i]);
  }
  const crossed=crossedBins.size;
  return {hasData:polar.n.some(n=>n>0),inner,outer,rawInner:polar.lo,rawOuter:polar.hi,
    innerSupports:innerFit.supports,outerSupports:outerFit.supports,
    innerMeta:innerFit.meta,outerMeta:outerFit.meta,anchors,crossed,maxDistance,
    algorithms:{inner:options.innerAlgorithm,outer:options.outerAlgorithm},pad};
}
function estimateCurve2d(curve){
  const ids=new Set();
  if(!curve.hasData)return ids;
  for(let rb=0;rb<50;rb++)for(let zb=0;zb<50;zb++){
    const r=(rb+.5)*10,z=(zb+.5)*10,d=Math.hypot(r,z);
    if(d>CURVE_L)continue;
    const angle=Math.min(89,Math.floor(Math.atan2(r,z)*180/Math.PI));
    const a=curve.inner[angle],b=curve.outer[angle];
    if(curveFinite(a)&&curveFinite(b)&&d>=a-1e-8&&d<=b+1e-8)ids.add(rb*50+zb);
  }
  return ids;
}
function lowerBound(values,target){let lo=0,hi=values.length;while(lo<hi){const mid=(lo+hi)>>1;if(values[mid]<target)lo=mid+1;else hi=mid}return lo}
function upperBound(values,target){let lo=0,hi=values.length;while(lo<hi){const mid=(lo+hi)>>1;if(values[mid]<=target)lo=mid+1;else hi=mid}return lo}
function directDistanceBins(directBits){
  const bins=Array.from({length:90},()=>[]);
  for(let id=0;id<NBITS.direct;id++)if(bitHas(directBits,id)&&VOX_ANGLE[id]!==255)bins[VOX_ANGLE[id]].push(VOX_DIST[id]);
  for(const a of bins)a.sort((x,y)=>x-y);
  return bins;
}
function estimateCurve3d(curve,directBins){
  let count=0,extra=0,top=new Uint8Array(10000);
  if(!curve.hasData)return {count:0,extra:0,top};
  for(let angle=0;angle<90;angle++){
    const a=curve.inner[angle],b=curve.outer[angle];if(!curveFinite(a)||!curveFinite(b))continue;
    const all=VOX_DIST_BY_ANGLE[angle],direct=directBins[angle];
    const n=upperBound(all,b+1e-8)-lowerBound(all,a-1e-8);
    const observed=upperBound(direct,b+1e-8)-lowerBound(direct,a-1e-8);
    count+=n;extra+=n-observed;
  }
  return {count,extra,top};
}
function voxelGridWithinLength(){
  for(let id=0;id<NBITS.ring;id++)if(VOX_ANGLE[id]!==255&&VOX_DIST[id]>CURVE_L+1e-6)return false;
  return true;
}
function curveOutliers(polar,curve){
  let count=0,max=0;
  for(let i=0;i<90;i++)if(polar.n[i]>0){
    if(curveFinite(curve.inner[i])&&polar.lo[i]<curve.inner[i]-1e-7){count++;max=Math.max(max,curve.inner[i]-polar.lo[i])}
    if(curveFinite(curve.outer[i])&&polar.hi[i]>curve.outer[i]+1e-7){count++;max=Math.max(max,polar.hi[i]-curve.outer[i])}
  }
  return {count,max};
}
function curve2dSummary(ids){
  let gap=0,outer=0;
  for(const id of ids){const r=Math.floor(id/50),z=id%50;if(r>=2&&r<8&&z>=42&&z<50)gap++;if(r>=35)outer++}
  return {gap,outer};
}
function curveFitText(meta,algorithm){
  if(meta.empty)return 'keine Messpunkte';
  if(meta.mode==='inner-supported')return 'stützender Basiskreis R='+meta.rad.toFixed(1)+' mm; RMSE='+meta.rmse.toFixed(1)+' mm';
  if(algorithm==='baseCircle')return 'R='+(meta.rad||0).toFixed(1)+' mm; RMSE='+(meta.rmse||0).toFixed(1)+' mm';
  if(algorithm==='offsetCircle'||algorithm==='enclosing')return 'c=('+meta.cr.toFixed(1)+', '+meta.cz.toFixed(1)+') mm; R='+meta.rad.toFixed(1)+' mm; RMSE='+meta.rmse.toFixed(1)+' mm';
  if(algorithm==='adaptive')return 'RMSE='+meta.rmse.toFixed(1)+' mm; max. Restlücke='+meta.maxAdaptiveMiss.toFixed(1)+' mm; Stützpunkte='+meta.supportCount;
  if(algorithm==='spline'||algorithm==='bezier')return 'RMSE='+meta.rmse.toFixed(1)+' mm; Stütz-/Handlepunkte='+meta.supportCount;
  return 'Messkontur';
}
function evaluateCurve(polar,rows,opts,directBins,measured,direct){
  const fitted=calculateHull(polar,opts);
  const ids=estimateCurve2d(fitted),vox=estimateCurve3d(fitted,directBins);
  let extra2=0;for(const id of ids)if(!bitHas(measured,id))extra2++;
  const reg=curve2dSummary(ids),outside=curveOutliers(polar,fitted);
  return {fitted,ids,vox,extra2,reg,outside};
}
function drawCurveMarker(ctx,x,y,color,size,shape){
  ctx.fillStyle=color;
  if(shape==='square')ctx.fillRect(x-size,y-size,size*2,size*2);
  else if(shape==='diamond'){ctx.beginPath();ctx.moveTo(x,y-size);ctx.lineTo(x+size,y);ctx.lineTo(x,y+size);ctx.lineTo(x-size,y);ctx.closePath();ctx.fill()}
  else{ctx.beginPath();ctx.arc(x,y,size,0,Math.PI*2);ctx.fill()}
}
function drawCurvePath(ctx,plot,curve,color,width,dash,endpoints=null){
  const {m,pw,ph}=plot,px=r=>m.l+r/CURVE_L*pw,py=z=>m.t+(CURVE_L-z)/CURVE_L*ph;
  ctx.save();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash||[]);
  let active=false,first=-1,last=-1,startAt=0;
  for(let i=0;i<90;i++)if(curveFinite(curve[i])){if(first<0)first=i;last=i}
  if(endpoints&&endpoints.top&&first>=0){
    ctx.beginPath();const p=curvePoint(-.5,CURVE_L);ctx.moveTo(px(p[0]),py(p[1]));
    const q=curvePoint(first,curve[first]);ctx.lineTo(px(q[0]),py(q[1]));active=true;startAt=first+1;
  }
  for(let i=startAt;i<90;i++){
    const d=curve[i];
    if(!curveFinite(d)){if(active){ctx.stroke();active=false}continue}
    if(active&&i>0&&!curveFinite(curve[i-1])){ctx.stroke();active=false}
    const p=curvePoint(i,d),x=px(p[0]),y=py(p[1]);
    if(!active){ctx.beginPath();ctx.moveTo(x,y);active=true}else ctx.lineTo(x,y);
  }
  if(active&&endpoints&&endpoints.bottom&&last>=0)ctx.stroke();
  if(endpoints&&endpoints.bottom&&last>=0){
    const q=curvePoint(last,curve[last]),p=curvePoint(89.5,endpoints.bottom.r);
    ctx.beginPath();ctx.moveTo(px(q[0]),py(q[1]));ctx.lineTo(px(p[0]),py(p[1]));ctx.stroke();
    active=false;
  }
  if(active)ctx.stroke();ctx.restore();
}
function drawCurvePanel(polar,result){
  const canvas=document.getElementById('smoothCurve'),ctx=canvas.getContext('2d');
  const plot=drawAxes(ctx,canvas.width,canvas.height,[0,CURVE_L],[0,CURVE_L],['r (mm)','z (mm)']);
  const px=r=>plot.m.l+r/CURVE_L*plot.pw,py=z=>plot.m.t+(CURVE_L-z)/CURVE_L*plot.ph;
  if(!result.fitted.hasData){ctx.fillStyle='#526678';ctx.font='16px system-ui';ctx.textAlign='center';ctx.fillText('Keine Messreihen ausgewählt · keine Hülle geschätzt',canvas.width/2,canvas.height/2);return}
  ctx.save();ctx.setLineDash([6,5]);ctx.strokeStyle='#8c9ba4';ctx.lineWidth=1.5;ctx.beginPath();
  for(let a=0;a<=90;a++){const t=a*Math.PI/180,r=CURVE_L*Math.sin(t),z=CURVE_L*Math.cos(t),x=px(r),y=py(z);if(a===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)}
  ctx.stroke();ctx.restore();
  let start=0;
  while(start<90){
    while(start<90&&(!curveFinite(result.fitted.inner[start])||!curveFinite(result.fitted.outer[start])))start++;
    if(start>=90)break;
    let end=start;while(end+1<90&&curveFinite(result.fitted.inner[end+1])&&curveFinite(result.fitted.outer[end+1]))end++;
    if(end>start){
      const fill=[];
      for(let i=start;i<=end;i++){const p=curvePoint(i,result.fitted.outer[i]);fill.push([px(p[0]),py(p[1])])}
      for(let i=end;i>=start;i--){const p=curvePoint(i,result.fitted.inner[i]);fill.push([px(p[0]),py(p[1])])}
      ctx.beginPath();ctx.moveTo(fill[0][0],fill[0][1]);for(const p of fill.slice(1))ctx.lineTo(p[0],p[1]);ctx.closePath();ctx.fillStyle='rgba(76,139,96,.18)';ctx.fill();
    }
    start=end+1;
  }
  drawCurvePath(ctx,plot,polar.lo,'rgba(8,125,154,.72)',1.2,[3,3]);
  drawCurvePath(ctx,plot,polar.hi,'rgba(8,125,154,.72)',1.2,[3,3]);
  for(const key of ['lo','hi']){
    ctx.save();ctx.fillStyle='rgba(8,125,154,.48)';
    for(let i=0;i<90;i++)if(polar.n[i]>0&&curveFinite(polar[key][i])){
      const p=curvePoint(i,polar[key][i]);drawCurveMarker(ctx,px(p[0]),py(p[1]),'rgba(8,125,154,.48)',1.8);
    }
    ctx.restore();
  }
  let minimum=null,maximum=null;
  for(let i=0;i<90;i++)if(polar.n[i]>0){
    if(curveFinite(polar.lo[i])&&(!minimum||polar.lo[i]<minimum.d))minimum={i,d:polar.lo[i]};
    if(curveFinite(polar.hi[i])&&(!maximum||polar.hi[i]>maximum.d))maximum={i,d:polar.hi[i]};
  }
  ctx.save();ctx.font='11px system-ui';ctx.fillStyle='#172b3a';ctx.textAlign='left';
  for(const [item,label] of [[minimum,'min'],[maximum,'max']])if(item){
    const p=curvePoint(item.i,item.d),x=px(p[0]),y=py(p[1]);drawCurveMarker(ctx,x,y,'#172b3a',5,'circle');
    ctx.fillText(label+' '+item.d.toFixed(1)+' mm',x+7,y-7);
  }
  ctx.restore();
  drawCurvePath(ctx,plot,result.fitted.inner,'#2768a4',2.2,[]);
  drawCurvePath(ctx,plot,result.fitted.outer,'#d97815',2.4,[],result.fitted.anchors);
  for(const [which,supports] of [['inner',result.fitted.innerSupports],['outer',result.fitted.outerSupports]]){
    const color=which==='inner'?'#2768a4':'#d97815';
    for(const s of supports){const p=curvePoint(s.index,s.value);drawCurveMarker(ctx,px(p[0]),py(p[1]),color,3,s.handle?'square':(s.adaptive?'diamond':'circle'))}
  }
  for(const [which,meta] of [['inner',result.fitted.innerMeta],['outer',result.fitted.outerMeta]]){
    if(curveFinite(meta.cr)&&curveFinite(meta.cz)&&(result.fitted.algorithms[which]==='offsetCircle'||result.fitted.algorithms[which]==='enclosing')){
      drawCurveMarker(ctx,px(meta.cr),py(meta.cz),which==='inner'?'#2768a4':'#d97815',5,'diamond');
    }
  }
  if(result.fitted.anchors.top)drawCurveMarker(ctx,px(0),py(CURVE_L),'#172b3a',5,'square');
  if(result.fitted.anchors.bottom)drawCurveMarker(ctx,px(result.fitted.anchors.bottom.r),py(0),'#172b3a',5,'square');
}
function curveTopProjection(curve,directBits){
  const estimated=new Uint8Array(10000),measured=new Uint8Array(10000);
  if(!curve.hasData)return {estimated,measured};
  for(let id=0;id<NBITS.ring;id++){
    const angle=VOX_ANGLE[id];if(angle===255)continue;
    const top=Math.floor(id/5000)*100+(Math.floor(id/50)%100);
    if(bitHas(directBits,id))measured[top]=1;
    const a=curve.inner[angle],b=curve.outer[angle],d=VOX_DIST[id];
    if(curveFinite(a)&&curveFinite(b)&&d>=a-1e-8&&d<=b+1e-8)estimated[top]=1;
  }
  return {estimated,measured};
}
function drawSmoothTop(projection){
  const canvas=document.getElementById('smoothTop'),ctx=canvas.getContext('2d');
  const plot=drawAxes(ctx,canvas.width,canvas.height,[-500,500],[-500,500],['x (mm)','y (mm)']);
  const cw=plot.pw/100,ch=plot.ph/100;
  for(let x=0;x<100;x++)for(let y=0;y<100;y++){
    const id=x*100+y;if(!projection.estimated[id]&&!projection.measured[id])continue;
    const color=projection.measured[id]?'rgba(8,125,154,.72)':'rgba(217,120,21,.48)';
    const left=plot.m.l+x*cw,top=plot.m.t+(99-y)*ch;
    ctx.fillStyle=color;ctx.fillRect(left,top,cw+.25,ch+.25);
  }
  if(!projection.estimated.some(v=>v)&&!projection.measured.some(v=>v)){
    ctx.fillStyle='#526678';ctx.font='14px system-ui';ctx.textAlign='center';
    ctx.fillText('Keine ausgewählten TCP-Zellen',canvas.width/2,canvas.height/2);
  }
}
function renderCurve(rows,polar){
  const algI=document.getElementById('innerAlgorithm').value,algO=document.getElementById('outerAlgorithm').value;
  const opts={innerAlgorithm:algI,outerAlgorithm:algO,supportCount:Number(document.getElementById('supportCount').value),
    smoothing:Number(document.getElementById('smoothness').value)/100,pad:Number(document.getElementById('curvePad').value),
    adaptiveTolerance:Number(document.getElementById('adaptiveTolerance').value),
    fixTop:document.getElementById('fixTop').checked,fixBottom:document.getElementById('fixBottom').checked};
  document.getElementById('smoothValue').textContent=Math.round(opts.smoothing*100)+'%';
  document.getElementById('curvePadValue').textContent=opts.pad+' mm';
  document.getElementById('adaptiveToleranceValue').textContent=opts.adaptiveTolerance+' mm';
  const measured=unionBits(rows,'fold'),direct=unionBits(rows,'direct'),directBins=directDistanceBins(direct);
  const current=evaluateCurve(polar,rows,opts,directBins,measured,direct);drawCurvePanel(polar,current);
  drawSmoothTop(curveTopProjection(current.fitted,direct));
  const summary=document.getElementById('curveSummary');
  summary.innerHTML=cell('geometrische r-z-Zellen',comma(current.ids.size),'extra')+
    cell('Zusatz r-z-Zellen gegenüber Messung',comma(current.extra2),'extra')+
    cell('geschätzte 3D-Voxel · ≤ L',comma(current.vox.count),'extra')+
    cell('Zusatz 3D gegenüber direkten TCPs',comma(current.vox.extra),'extra')+
    cell('obere Lücke · Schätzung',current.reg.gap+' / 48','extra')+
    cell('Außenbereich r≥350 mm · Schätzung',comma(current.reg.outer),'extra')+
    cell('Mess-Extrema außerhalb',comma(current.outside.count))+
    cell('max. Abweichung · ≤ L',current.outside.max.toFixed(1)+' mm')+
    cell('Kurvenkreuzungen korrigiert',comma(current.fitted.crossed))+
    cell('größter Kurvenabstand',current.fitted.maxDistance.toFixed(1)+' mm');
  const anchor=(current.fitted.anchors.top||current.fitted.anchors.bottom);
  const anchorText=anchor?'<br><b>Außen-Endpunkte:</b> '+
    (current.fitted.anchors.top?'oben ':'')+(current.fitted.anchors.bottom?'unten ':'')+
    (anchor.mode==='fit'?'als Fit-Endbedingung; benachbarte Kurve mit angepasst':'nach dem Fit fixiert; Kurveninneres bleibt unverändert'):'';
  document.getElementById('curveFitDetails').innerHTML=
    '<b>Innen:</b> '+curveFitText(current.fitted.innerMeta,algI)+'<br>'+
    '<b>Außen:</b> '+curveFitText(current.fitted.outerMeta,algO)+
    anchorText+
    (current.fitted.anchors.bottom?'<br><b>Unterer Fixpunkt:</b> r='+current.fitted.anchors.bottom.r.toFixed(1)+' mm; z=0 mm':'')+
    '<br>Stützpunkte werden als Quadrate, Kreismittelpunkte als Rauten gezeigt.';
  const rowsHtml=[];
  for(const algo of CURVE_ALGORITHMS){
    const one=evaluateCurve(polar,rows,Object.assign({},opts,{innerAlgorithm:algo.id,outerAlgorithm:algo.id}),directBins,measured,direct);
    const rmseI=one.fitted.innerMeta.empty?'—':one.fitted.innerMeta.rmse.toFixed(1);
    const rmseO=one.fitted.outerMeta.empty?'—':one.fitted.outerMeta.rmse.toFixed(1);
    const adaptiveMiss=algo.id==='adaptive'&&!one.fitted.outerMeta.empty?
      one.fitted.outerMeta.maxAdaptiveMiss.toFixed(1):'—';
    rowsHtml.push('<tr><td>'+algo.label+'</td><td>'+rmseI+' / '+rmseO+'</td>'+
      '<td>'+comma(one.ids.size)+'</td><td>'+comma(one.extra2)+'</td><td>'+comma(one.vox.count)+'</td>'+
      '<td>'+comma(one.vox.extra)+'</td><td>'+comma(one.outside.count)+'</td><td>'+adaptiveMiss+'</td></tr>');
  }
  document.getElementById('algorithmComparison').innerHTML=
    '<table class=\"curve-table\"><thead><tr><th>Algorithmus · innen=außen</th><th>RMSE I/A · mm</th><th>r-z-Zellen</th>'+
    '<th>zusätzliche r-z</th><th>3D-Voxel ≤ L</th><th>zusätzliche 3D</th><th>Extrema außen</th><th>adaptive Restlücke · mm</th></tr></thead><tbody>'+ 
    rowsHtml.join('')+'</tbody></table>';
}
function applyQuickIds(ids){
  const wanted=new Set(ids);
  for(const row of DATA.series){const el=document.querySelector('[data-id=\"'+row.id+'\"]');if(el)el.checked=wanted.has(row.id)}
  render();
}
function setupHullControls(){
  const quick={
    'selectCoreBursts':['v31_slow','v31_fast','v34_burst_hold_random'],
    'selectSlowBurst':['v34_slow_fade_triangle','v34_burst_hold_random'],
    'selectSpeedBurst':['v34_speed_fade_triangle','v34_burst_hold_random'],
    'selectBothFadesBurst':['v34_slow_fade_triangle','v34_speed_fade_triangle','v34_burst_hold_random']
  };
  for(const [id,rows] of Object.entries(quick))document.getElementById(id).onclick=()=>applyQuickIds(rows);
  for(const id of ['innerAlgorithm','outerAlgorithm','supportCount','smoothness','adaptiveTolerance','curvePad','fixTop','fixBottom']){
    const el=document.getElementById(id);el.addEventListener(id==='fixTop'||id==='fixBottom'?'change':'input',render);
  }
}

