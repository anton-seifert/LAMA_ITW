"""Export offline playback for four-module mechanics traces.

Run the probe that writes ``damping-traces.json`` first, then:

    python -m robots.conti.mechanics_trace_view

The resulting HTML is self-contained and can be opened from disk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT = ROOT / "logs/conti/experiments/mechanics-damping-20261227"
DEFAULT_INPUT = DEFAULT_EXPERIMENT / "damping-traces.json"
DEFAULT_OUTPUT = DEFAULT_EXPERIMENT / "mechanics-damping-4module.html"


HTML = r'''<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Conti · Mechanikspur mit vier Modulen</title>
<style>
:root{color-scheme:dark;--bg:#101820;--card:#18232d;--line:#2c3b48;--text:#eef3f6;--muted:#a9bac6;--cyan:#78d6df;--amber:#f0bb70;--purple:#bda4ff}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(145deg,#101820,#0c131a 65%);color:var(--text);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1360px;margin:auto;padding:26px 24px 34px}.head{display:flex;justify-content:space-between;align-items:flex-start;gap:24px;margin-bottom:18px}.eyebrow{color:var(--cyan);font-size:12px;letter-spacing:.13em;text-transform:uppercase;font-weight:700}h1{font-size:clamp(25px,3vw,38px);line-height:1.12;margin:5px 0 8px;letter-spacing:-.03em}.sub{color:var(--muted);max-width:800px;margin:0}.badge{border:1px solid var(--line);border-radius:999px;padding:7px 11px;color:var(--muted);white-space:nowrap;font-size:12px;background:#141e27}
.toolbar,.card{background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:0 12px 30px #0002}.toolbar{padding:14px 16px;margin:18px 0;display:grid;grid-template-columns:auto minmax(180px,1fr) auto;gap:14px;align-items:center}.controls{display:flex;gap:8px;align-items:center}button,select{background:#23313d;color:var(--text);border:1px solid #405363;border-radius:9px;padding:9px 13px;font:inherit}button{cursor:pointer}button:hover{background:#2b3d4c}select{max-width:320px}.time{font-variant-numeric:tabular-nums;color:var(--cyan);min-width:76px;text-align:right}input[type=range]{width:100%;accent-color:var(--cyan)}
.grid{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(320px,.9fr);gap:16px}.card{padding:17px 18px}.card-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:10px}.card h2{font-size:18px;margin:0 0 3px}.hint{font-size:12px;color:var(--muted)}.mini{font-size:12px;color:var(--muted);text-align:right}.svgbox{width:100%;overflow:hidden;border-radius:11px;background:radial-gradient(ellipse at 50% 45%,#202e39,#131d26 70%)}svg{display:block;width:100%;height:auto}.simsvg{aspect-ratio:760/510}.chartsvg{aspect-ratio:600/400}.legend{display:flex;flex-wrap:wrap;gap:9px 18px;margin:10px 0 0;color:var(--muted);font-size:12px}.key{display:inline-flex;align-items:center;gap:7px}.swatch{width:18px;height:4px;border-radius:5px;background:var(--cyan)}.swatch.base{background:var(--purple);height:0;border-top:2px dashed var(--purple)}.swatch.video{background:var(--amber)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:12px}.stat{background:#121c24;border:1px solid #253440;border-radius:10px;padding:9px 10px}.stat b{display:block;color:var(--muted);font-size:10px;letter-spacing:.08em;text-transform:uppercase;margin-bottom:3px}.stat span{font-variant-numeric:tabular-nums}.note{border-left:3px solid var(--amber);background:#201f1d;border-radius:7px;padding:10px 12px;color:#e5d6c3;font-size:12px;margin-top:12px}.note strong{color:#ffd69e}.foot{color:var(--muted);font-size:12px;margin-top:15px}.error{padding:25px;color:#ffd69e}
@media(max-width:850px){main{padding:18px 12px}.grid{grid-template-columns:1fr}.toolbar{grid-template-columns:1fr}.controls{justify-content:space-between}.time{text-align:left}.stats{grid-template-columns:repeat(2,1fr)}.head{display:block}.badge{display:inline-block;margin-top:10px}}
</style>
</head>
<body>
<main>
<header class="head">
 <div><div class="eyebrow">Mechanics probe · Policy-frei</div><h1>Vier Module in Bewegung</h1><p class="sub">Synchroner Zeitregler für die 2D-XZ-Simulation und die separat gemessene Videoprojektion der Spitze.</p></div>
 <div class="badge">Offline-Export · Daten eingebettet</div>
</header>
<div class="toolbar">
 <div class="controls"><button id="play" type="button">▶ Abspielen</button><button id="pause" type="button">Ⅱ Pause</button><select id="caseSelect" aria-label="Versuchsfall"></select></div>
 <input id="time" type="range" min="0" max="1" step="0.01" value="0" aria-label="Zeit">
 <div class="time" id="clock">0.000 s</div>
</div>
<section class="grid">
 <article class="card">
  <div class="card-head"><div><h2>Simulation · XZ in mm</h2><div class="hint" id="simSub"></div></div><div class="mini">4 Module · Grenzen markiert</div></div>
  <div class="svgbox"><svg class="simsvg" id="simSvg" viewBox="0 0 760 510" role="img" aria-label="Simulierte viermodulige Roboterpose im XZ-Schnitt"></svg></div>
  <div class="legend"><span class="key"><i class="swatch"></i>Simulationssegmente</span><span class="key"><i class="swatch base"></i>bewegte Basis</span><span>Farbe markiert weich die Nähe zu 45° pro Modul; kein harter Grenzwert.</span></div>
  <div class="stats" id="simStats"></div>
 </article>
 <article class="card">
  <div class="card-head"><div><h2>Spitzenauslenkung · normiert</h2><div class="hint" id="videoSub"></div></div><div class="mini" id="videoId"></div></div>
  <div class="svgbox"><svg class="chartsvg" id="videoSvg" viewBox="0 0 600 400" role="img" aria-label="Normierte Spitzenbewegungen von Simulation und Videoprojektion über gemeinsamer Zeit"></svg></div>
  <div class="legend"><span class="key"><i class="swatch"></i>Simulation · TCP-X</span><span class="key"><i class="swatch video"></i>Video · projizierte Spitzen-X</span></div>
  <div class="note" id="videoNote"></div>
 </article>
</section>
<p class="foot" id="meta"></p>
</main>
<script>
const TRACE = __TRACE_JSON__;
const $ = id => document.getElementById(id);
const select = $('caseSelect'), slider = $('time');
let currentCase = 0, currentTime = 0, playing = false, previousFrame = 0;
const number = (v, d=1) => Number.isFinite(v) ? Number(v).toFixed(d) : '–';
const clamp = (v,a,b) => Math.max(a,Math.min(b,v));
function safeText(value){return value == null ? '' : String(value)}
function simTime(s){return Number.isFinite(s.aligned_t_s)?s.aligned_t_s:s.t_s}
function videoTime(s){return Number.isFinite(s.aligned_t_s)?s.aligned_t_s:s.t_s}
function interpolate(samples, t, key, timeKey='plot_t'){
  if(!samples || !samples.length) return null;
  if(t <= samples[0][timeKey]) return samples[0][key];
  if(t >= samples[samples.length-1][timeKey]) return samples[samples.length-1][key];
  let lo=0, hi=samples.length-1;
  while(hi-lo>1){const mid=(lo+hi)>>1;if(samples[mid][timeKey]<=t)lo=mid;else hi=mid;}
  const a=samples[lo], b=samples[hi], f=(t-a[timeKey])/(b[timeKey]-a[timeKey]||1);
  const av=a[key], bv=b[key];
  if(Array.isArray(av)) return av.map((v,i)=>Array.isArray(v)?v.map((q,j)=>q+(bv[i][j]-q)*f):v+(bv[i]-v)*f);
  return av+(bv-av)*f;
}
function moduleColor(angle){
  const f=clamp(Math.abs(angle||0)/45,0,1);
  const a=[105,205,213], b=[241,139,92], c=a.map((v,i)=>Math.round(v+(b[i]-v)*f));
  return `rgb(${c.join(',')})`;
}
function active(){return TRACE.cases[currentCase]}
function simDomain(samples){
  let xs=[],zs=[];
  for(const s of samples) for(const p of s.boundary_xz_mm||[]){xs.push(p[0]);zs.push(p[1]);}
  let minX=Math.min(...xs), maxX=Math.max(...xs), minZ=Math.min(...zs), maxZ=Math.max(...zs);
  if(!Number.isFinite(minX)){minX=-200;maxX=200;minZ=0;maxZ=450;}
  const pad=30; minX-=pad;maxX+=pad;minZ-=pad;maxZ+=pad;
  const w=760,h=510,plotW=660,plotH=420,scale=Math.min(plotW/(maxX-minX||1),plotH/(maxZ-minZ||1));
  const cx=(minX+maxX)/2,cz=(minZ+maxZ)/2;
  return {x:v=>w/2+(v-cx)*scale,y:v=>h/2-(v-cz)*scale,minX,maxX,minZ,maxZ,scale};
}
function renderSim(c,t){
  const svg=$('simSvg'), samples=(c.samples||[]).map(s=>({...s,plot_t:simTime(s)})).sort((a,b)=>a.plot_t-b.plot_t), pose=interpolate(samples,t,'boundary_xz_mm')||[];
  const angles=interpolate(samples,t,'module_bend_deg')||[];
  const baseX=interpolate(samples,t,'base_x_mm'), baseZ=interpolate(samples,t,'base_z_mm');
  const d=simDomain(samples), W=760,H=510;
  let out='';
  const grid=50;
  for(let x=Math.ceil(d.minX/grid)*grid;x<=d.maxX;x+=grid){const px=d.x(x);out+=`<line x1="${px}" y1="24" x2="${px}" y2="480" stroke="#293944" stroke-width="1"/><text x="${px}" y="495" fill="#8fa2ae" font-size="11" text-anchor="middle">${x}</text>`;}
  for(let z=Math.ceil(d.minZ/grid)*grid;z<=d.maxZ;z+=grid){const py=d.y(z);out+=`<line x1="38" y1="${py}" x2="722" y2="${py}" stroke="#293944" stroke-width="1"/><text x="30" y="${py+4}" fill="#8fa2ae" font-size="11" text-anchor="end">${z}</text>`;}
  out+='<text x="714" y="495" fill="#c4d2da" font-size="12">X [mm]</text><text x="43" y="38" fill="#c4d2da" font-size="12">Z [mm]</text>';
  const tipPath=samples.filter(s=>s.plot_t<=t).map(s=>`${d.x(s.tip_x_mm)},${d.y(s.tip_z_mm)}`).join(' ');
  if(tipPath)out+=`<polyline points="${tipPath}" fill="none" stroke="#78d6df" stroke-opacity=".32" stroke-width="2"/>`;
  const basePath=samples.filter(s=>s.plot_t<=t).map(s=>`${d.x(s.base_x_mm)},${d.y(s.base_z_mm)}`).join(' ');
  if(basePath)out+=`<polyline points="${basePath}" fill="none" stroke="#bda4ff" stroke-opacity=".54" stroke-width="2" stroke-dasharray="5 5"/>`;
  for(let i=0;i<pose.length-1;i++){
    const x1=d.x(pose[i][0]),y1=d.y(pose[i][1]),x2=d.x(pose[i+1][0]),y2=d.y(pose[i+1][1]);
    const angle=angles[i]||0, color=moduleColor(angle);
    out+=`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="10" stroke-linecap="round"/><text x="${(x1+x2)/2}" y="${(y1+y2)/2-11}" fill="#f2f6f7" stroke="#13202a" stroke-width="3" paint-order="stroke" font-size="12" text-anchor="middle">M${i+1} · ${number(angle,0)}°</text>`;
  }
  for(let i=0;i<pose.length;i++)out+=`<circle cx="${d.x(pose[i][0])}" cy="${d.y(pose[i][1])}" r="${i===0?6:5}" fill="${i===0?'#bda4ff':'#eaf3f6'}" stroke="#101820" stroke-width="2"/>`;
  if(Number.isFinite(baseX)&&Number.isFinite(baseZ))out+=`<circle cx="${d.x(baseX)}" cy="${d.y(baseZ)}" r="9" fill="none" stroke="#bda4ff" stroke-width="2"/><text x="${d.x(baseX)+12}" y="${d.y(baseZ)+4}" fill="#d5c8ff" font-size="12">Basis</text>`;
  svg.innerHTML=out;
  const tip=pose[pose.length-1]||[NaN,NaN];
  $('simSub').textContent=`${safeText(c.label||c.case_id)} · t = ${number(t,3)} s · ${safeText(c.bending_law)}`;
  const stats=[['Spitze X',`${number(tip[0])} mm`],['Spitze Z',`${number(tip[1])} mm`],['Basis X',`${number(baseX)} mm`],['Basis Z',`${number(baseZ)} mm`]];
  $('simStats').innerHTML=stats.map(([a,b])=>`<div class="stat"><b>${a}</b><span>${b}</span></div>`).join('');
}
function renderVideo(c,t){
  const svg=$('videoSvg'), sim=(c.samples||[]).map(s=>({...s,plot_t:simTime(s)})).sort((a,b)=>a.plot_t-b.plot_t), all=(c.video_samples||[]).filter(s=>Number.isFinite(s.tip_x_px));
  $('videoId').textContent=safeText(c.video_id||'');
  if(!all.length){svg.innerHTML='<text x="300" y="190" fill="#a9bac6" text-anchor="middle">Keine Videomesswerte in diesem Fall</text>'; $('videoSub').textContent='';$('videoNote').textContent='Videoreferenz nicht vorhanden.';return;}
  const samples=all.map(s=>({...s,plot_t:videoTime(s)})).sort((a,b)=>a.plot_t-b.plot_t);
  const t0=Math.min(sim[0]?.plot_t??0,samples[0].plot_t),t1=Math.max(sim[sim.length-1]?.plot_t??0,samples[samples.length-1].plot_t);
  const simRest=Number.isFinite(c.rest_center_x_mm)?c.rest_center_x_mm:0;
  const simOrigin=sim.reduce((best,s)=>Math.abs(s.plot_t)<Math.abs(best.plot_t)?s:best,sim[0]);
  const simDenom=Math.abs(simOrigin.tip_x_mm-simRest)||1;
  const simValue=s=>Number.isFinite(s.normalized_tip_offset_rest_center)?s.normalized_tip_offset_rest_center:(s.tip_x_mm-simRest)/simDenom;
  const ref=c.video_reference||{}, videoRest=Number.isFinite(ref.rest_center_x_px)?ref.rest_center_x_px:(samples[0].rest_center_x_px??0);
  const videoOrigin=samples.reduce((best,s)=>Math.abs(s.plot_t)<Math.abs(best.plot_t)?s:best,samples[0]);
  const videoDenom=Math.abs(videoOrigin.tip_x_px-videoRest)||1;
  const videoValue=s=>Number.isFinite(s.normalized_tip_offset_rest_center)?s.normalized_tip_offset_rest_center:(s.tip_x_px-videoRest)/videoDenom;
  const simPoints=sim.map(s=>[s.plot_t,simValue(s)]),videoPoints=samples.map(s=>[s.plot_t,videoValue(s)]);
  let ymin=Math.min(-1.1,...simPoints.map(p=>p[1]),...videoPoints.map(p=>p[1])),ymax=Math.max(.2,...simPoints.map(p=>p[1]),...videoPoints.map(p=>p[1]));
  if(ymin===ymax){ymin-=.2;ymax+=.2;} const ypad=Math.max(.15,(ymax-ymin)*.1);ymin-=ypad;ymax+=ypad;
  const L=58,R=570,T=28,B=344, px=v=>L+(v-t0)/(t1-t0||1)*(R-L), py=v=>B-(v-ymin)/(ymax-ymin)*(B-T);
  let out='';
  for(let value=Math.ceil(ymin*2)/2;value<=ymax;value+=.5){const yy=py(value);out+=`<line x1="${L}" y1="${yy}" x2="${R}" y2="${yy}" stroke="${Math.abs(value)<.001?'#526472':'#293944'}"/><text x="${L-9}" y="${yy+4}" fill="#9fb0bb" font-size="11" text-anchor="end">${number(value,1)}</text>`;}
  for(let i=0;i<=5;i++){const value=t0+(t1-t0)*i/5, xx=px(value);out+=`<line x1="${xx}" y1="${T}" x2="${xx}" y2="${B}" stroke="#293944"/><text x="${xx}" y="${B+19}" fill="#9fb0bb" font-size="11" text-anchor="middle">${number(value,1)}</text>`;}
  out+=`<text x="${(L+R)/2}" y="386" fill="#c4d2da" font-size="12" text-anchor="middle">gemeinsame ausgerichtete Zeit [s]</text><text x="16" y="186" fill="#c4d2da" font-size="12" text-anchor="middle" transform="rotate(-90 16 186)">normierte X-Auslenkung</text>`;
  const asPolyline=points=>points.map(p=>`${px(p[0])},${py(p[1])}`).join(' ');
  out+=`<polyline points="${asPolyline(simPoints)}" fill="none" stroke="#78d6df" stroke-width="3" stroke-linejoin="round"/>`;
  out+=`<polyline points="${asPolyline(videoPoints)}" fill="none" stroke="#f0bb70" stroke-width="3" stroke-linejoin="round"/>`;
  out+=`<line x1="${px(0)}" y1="${T}" x2="${px(0)}" y2="${B}" stroke="#ffffff" stroke-opacity=".18" stroke-dasharray="3 5"/>`;
  const simNowRaw=interpolate(sim,t,'tip_x_mm','plot_t');
  const simNow=Number.isFinite(interpolate(sim,t,'normalized_tip_offset_rest_center','plot_t'))?interpolate(sim,t,'normalized_tip_offset_rest_center','plot_t'):(simNowRaw-simRest)/simDenom;
  const videoNowRaw=interpolate(samples,t,'tip_x_px','plot_t');
  const videoNow=Number.isFinite(interpolate(samples,t,'normalized_tip_offset_rest_center','plot_t'))?interpolate(samples,t,'normalized_tip_offset_rest_center','plot_t'):(videoNowRaw-videoRest)/videoDenom;
  if(t>=t0&&t<=t1){const xx=px(t);out+=`<line x1="${xx}" y1="${T}" x2="${xx}" y2="${B}" stroke="#eef3f6" stroke-opacity=".6" stroke-dasharray="4 5"/>`;if(Number.isFinite(simNow)&&t<=sim[sim.length-1].plot_t)out+=`<circle cx="${xx}" cy="${py(simNow)}" r="5" fill="#78d6df" stroke="#101820" stroke-width="2"/>`;if(Number.isFinite(videoNow)&&t>=samples[0].plot_t&&t<=samples[samples.length-1].plot_t)out+=`<circle cx="${xx}" cy="${py(videoNow)}" r="5" fill="#f0bb70" stroke="#101820" stroke-width="2"/>`;}
  svg.innerHTML=out;
  const uncertainty=Number.isFinite(ref.uncertainty_px)?` · Messunsicherheit ±${number(ref.uncertainty_px,0)} px`:'';
  const clipped=ref.tip_partly_clipped?' · Videospitze teilweise abgeschnitten':'';
  $('videoSub').textContent=`Gemeinsame Zeitmarke · beide auf t=0 → −1 normiert${uncertainty}${clipped}`;
  const hasZ=samples.some(s=>Number.isFinite(s.tip_z_px));
  const referenceText=Number.isFinite(ref.projected_length_px)?`Videoprojektion: Ruhelänge ${number(ref.projected_length_px,0)} px. `:'';
  $('videoNote').innerHTML=`<strong>Lesart:</strong> Beide x-Spuren sind um ihr Ruhezentrums-X zentriert und unabhängig normiert; kein Pixel-mm-Abgleich. ${referenceText}${hasZ?'z liegt als Bildkoordinate vor.':'Im Video ist nur die Spitzen-X-Projektion gemessen; z und zeitliche Basisbewegung fehlen.'}`;
}
function render(){const c=active(),t=Number(slider.value);currentTime=t;$('clock').textContent=`${number(t,3)} s`;$('meta').textContent=`MuJoCo ${safeText(TRACE.metadata?.mujoco_version)} · ${safeText(TRACE.metadata?.integrator)} · dt ${number(TRACE.metadata?.dt_s*1000,2)} ms · ${safeText(TRACE.metadata?.elements_per_module)} Elemente je Modul · Quelldaten ${safeText(TRACE.metadata?.source_revision)}`;renderSim(c,t);renderVideo(c,t);}
function frame(now){if(!playing)return;if(!previousFrame)previousFrame=now;const dt=(now-previousFrame)/1000;previousFrame=now;let next=Number(slider.value)+dt;if(next>=Number(slider.max)){next=Number(slider.max);playing=false;previousFrame=0;}$('time').value=String(next);render();if(playing)requestAnimationFrame(frame);}
TRACE.cases.forEach((c,i)=>{const option=document.createElement('option');option.value=String(i);option.textContent=c.label||c.case_id||`Fall ${i+1}`;select.appendChild(option);});
const bestDegressive=(TRACE.aggregate_scores||[]).filter(s=>s.bending_law==='degressive_tanh').sort((a,b)=>a.mean_normalized_delta_rms-b.mean_normalized_delta_rms)[0];
if(bestDegressive){const bestIndex=TRACE.cases.findIndex(c=>c.bending_law===bestDegressive.bending_law&&Math.abs(c.damping_nm_s_rad-bestDegressive.damping_nm_s_rad)<1e-12);if(bestIndex>=0)currentCase=bestIndex;}
select.value=String(currentCase);
select.addEventListener('change',()=>{currentCase=Number(select.value);const c=active(),last=Math.max(...(c.samples||[]).map(simTime));slider.max=String(last||0);slider.value='0';render();});
slider.addEventListener('input',render);$('play').addEventListener('click',()=>{if(!playing){playing=true;previousFrame=0;requestAnimationFrame(frame);}});$('pause').addEventListener('click',()=>{playing=false;previousFrame=0;});
if(TRACE.cases.length){const last=Math.max(...(active().samples||[]).map(simTime));slider.max=String(last||0);render();}else document.querySelector('main').innerHTML='<div class="error">Die Trace-Datei enthält keine Fälle.</div>';
</script>
</body>
</html>
'''


def validate(data: dict[str, Any]) -> None:
    if data.get("schema_version") != "conti.damping_trace.v1":
        raise ValueError("unsupported trace schema; expected conti.damping_trace.v1")
    if data.get("metadata", {}).get("modules") != 4:
        raise ValueError("this export is for exactly four simulated modules")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("trace file must contain at least one case")
    for case in cases:
        samples = case.get("samples")
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"case {case.get('case_id', '?')} has no samples")
        for sample in samples:
            boundaries = sample.get("boundary_xz_mm")
            if not isinstance(boundaries, list) or len(boundaries) != 5:
                raise ValueError(
                    f"case {case.get('case_id', '?')} needs five boundary_xz_mm points per sample"
                )
            if not all(isinstance(point, list) and len(point) == 2 for point in boundaries):
                raise ValueError("boundary_xz_mm must contain [x_mm, z_mm] pairs")
            if len(sample.get("module_bend_deg", [])) != 4:
                raise ValueError("each simulation sample must contain four module bend angles")


def export(input_path: Path, output_path: Path) -> None:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    validate(data)
    embedded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    embedded = embedded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(HTML.replace("__TRACE_JSON__", embedded), encoding="utf-8")
    print(f"Offline-HTML geschrieben: {output_path} ({output_path.stat().st_size:,} Bytes)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Trace JSON (damping_trace.v1).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Ziel für die selbstständige HTML-Datei.")
    args = parser.parse_args(argv)
    export(args.input, args.output)


if __name__ == "__main__":
    main()
