const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const cardPath = process.argv[2] ||
  "logs/conti/experiments/sweep-v3.4-patterns-20261228/huellenvergleich.html";
const html = fs.readFileSync(cardPath, "utf8");
const match = html.match(/<script>([\s\S]*?)<\/script>/);
assert.ok(match, "standalone card has an inline script");
assert.match(html, /<select id="innerAlgorithm">[\s\S]*?<option value="spline" selected>/,
  "generated HTML selects the inner PCHIP spline");
assert.match(html, /<select id="outerAlgorithm">[\s\S]*?<option value="adaptive" selected>/,
  "generated HTML selects the adaptive outer PCHIP");
assert.match(html, /<select id="supportCount">[\s\S]*?<option selected>4<\/option>/,
  "generated HTML selects four adaptive support points");
assert.match(html, /id="smoothness"[^>]*value="0"/,
  "generated HTML starts with zero smoothing");
assert.match(html, /id="adaptiveTolerance"[^>]*value="0"/,
  "generated HTML starts with zero adaptive tolerance");
assert.match(html, /id="curvePad"[^>]*value="9"/,
  "generated HTML starts with a 9 mm curve pad");
assert.match(html, /id="fixTop"[^>]*checked/,
  "generated HTML fixes the upper endpoint");
assert.match(html, /id="fixBottom"[^>]*checked/,
  "generated HTML fixes the lower endpoint");

const noOp = () => {};
const canvasContext = new Proxy({}, {
  get: (_target, key) => key === "measureText" ? () => ({width: 0}) : noOp,
  set: (target, key, value) => (target[key] = value, true),
});
const elements = new Map();
const inputs = new Map();
const list = {
  html: "",
  rows: [],
  addEventListener: noOp,
  querySelectorAll: () => list.rows,
  set innerHTML(value) {
    list.html = value;
    list.rows = [];
    for (const found of value.matchAll(/<input type="checkbox" data-id="([^"]+)"( checked)?/g)) {
      const input = {dataset: {id: found[1]}, checked: Boolean(found[2])};
      list.rows.push(input);
      inputs.set(found[1], input);
    }
  },
};
function getElement(id) {
  if (!elements.has(id)) {
    const defaults = {
      pad: "0", curvePad: "9", supportCount: "4", smoothness: "0", adaptiveTolerance: "0",
      innerAlgorithm: "spline", outerAlgorithm: "adaptive",
    };
    elements.set(id, {
      id, innerHTML: "", textContent: "",
      value: defaults[id] ?? "", checked: id === "showHull" || id === "fixTop" || id === "fixBottom",
      addEventListener: noOp, width: id === "top" ? 1000 : 900,
      height: id === "top" ? 560 : 600, getContext: () => canvasContext,
      onclick: noOp, oninput: noOp, onchange: noOp,
    });
  }
  return elements.get(id);
}
const document = {
  getElementById: id => id === "seriesList" ? list : getElement(id),
  querySelector: selector => {
    const found = selector.match(/data-id="([^"]+)"/);
    return found ? inputs.get(found[1]) : null;
  },
};
const context = vm.createContext({document, atob: globalThis.atob, Uint8Array,
  Float32Array, Math, Number, Array, Set, Map, JSON, console});
vm.runInContext(match[1], context);

assert.equal(list.rows.length, 113, "all historical groups, V3.4 patterns and seeds stay selectable");
assert.equal(getElement("lengthLabel").textContent, "500.0", "the qpos_spring length is displayed");
assert.deepEqual(Array.from(context.selectedRows(), x => x.id).sort(),
  ["v31_fast", "v31_slow", "v34_burst_hold_random"].sort(),
  "start selection is V3.1 slow+fast plus V3.4 bursts");
const actualUiSettings = {
  innerAlgorithm:getElement("innerAlgorithm").value,
  outerAlgorithm:getElement("outerAlgorithm").value,
  supportCount:Number(getElement("supportCount").value),
  smoothing:Number(getElement("smoothness").value),
  adaptiveTolerance:Number(getElement("adaptiveTolerance").value),
  pad:Number(getElement("curvePad").value),
  fixTop:getElement("fixTop").checked,fixBottom:getElement("fixBottom").checked,
};
const expectedUiSettings = {
  innerAlgorithm:"spline",outerAlgorithm:"adaptive",supportCount:4,smoothing:0,
  adaptiveTolerance:0,pad:9,fixTop:true,fixBottom:true,
};
assert.deepEqual(actualUiSettings, expectedUiSettings,
  "the first-render UI matches the requested reproducible screenshot settings");
assert.deepEqual(JSON.parse(JSON.stringify(vm.runInContext("HULL_DEFAULTS", context))),
  expectedUiSettings, "programmatic hull defaults match the HTML controls");
const initialHull = context.calculateHull(context.selectedPolar(context.selectedRows()), expectedUiSettings);
assert.ok(initialHull.maxDistance <= 500 + 1e-8, "the requested pad and fixed endpoints stay inside L");
assert.equal(initialHull.pad, 9, "the initial fit uses a 9 mm curve pad");
assert.equal(initialHull.anchors.top.mode, "fit", "the default upper endpoint is a fit condition");
assert.equal(initialHull.anchors.bottom.mode, "fit", "the default lower endpoint is a fit condition");
assert.equal(initialHull.outerMeta.supportCount, 8,
  "four adaptive supports plus two run ends and two boundary endpoints are used");
assert.ok(context.estimateCurve2d(initialHull).size > 0, "the start fit generates bounded r-z cells");
const initialRows = context.selectedRows();
const initialPolar = context.selectedPolar(initialRows);
const initialDirect = context.unionBits(initialRows, "direct");
const initialMeasured = context.unionBits(initialRows, "fold");
const initialEvaluation = context.evaluateCurve(initialPolar, initialRows, expectedUiSettings,
  context.directDistanceBins(initialDirect), initialMeasured, initialDirect);
function renderedMetric(label) {
  const escaped = label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const found = getElement("curveSummary").innerHTML.match(
    new RegExp("<span>" + escaped + "<\\/span><b>([^<]+)<\\/b>"));
  assert.ok(found, "curveSummary contains " + label);
  return found[1];
}
assert.equal(renderedMetric("geometrische r-z-Zellen"), context.comma(initialEvaluation.ids.size),
  "curveSummary reports the mixed PCHIP/adaptive r-z count");
assert.equal(renderedMetric("Zusatz r-z-Zellen gegenüber Messung"), context.comma(initialEvaluation.extra2),
  "curveSummary reports mixed-fit additions against direct measurements");
assert.equal(renderedMetric("geschätzte 3D-Voxel · ≤ L"), context.comma(initialEvaluation.vox.count),
  "curveSummary reports mixed-fit 3D voxel count");
assert.equal(renderedMetric("Zusatz 3D gegenüber direkten TCPs"), context.comma(initialEvaluation.vox.extra),
  "curveSummary reports mixed-fit additions against direct TCPs");
assert.equal(renderedMetric("obere Lücke · Schätzung"), initialEvaluation.reg.gap + " / 48",
  "curveSummary reports the mixed-fit upper gap");
assert.equal(renderedMetric("Außenbereich r≥350 mm · Schätzung"), context.comma(initialEvaluation.reg.outer),
  "curveSummary reports the mixed-fit outer region");
assert.equal(renderedMetric("Mess-Extrema außerhalb"), context.comma(initialEvaluation.outside.count),
  "curveSummary reports mixed-fit measured outliers");
assert.equal(renderedMetric("max. Abweichung · ≤ L"), initialEvaluation.outside.max.toFixed(1) + " mm",
  "curveSummary reports the largest measured miss");
assert.equal(renderedMetric("Kurvenkreuzungen korrigiert"), context.comma(initialEvaluation.fitted.crossed),
  "curveSummary reports any corrected crossings");
assert.equal(renderedMetric("größter Kurvenabstand"), initialEvaluation.fitted.maxDistance.toFixed(1) + " mm",
  "curveSummary reports the padded and clipped maximum distance");
console.log("initial mixed curveSummary", JSON.stringify({
  inner:"PCHIP",outer:"adaptive",pad:initialHull.pad,
  rmseInner:initialHull.innerMeta.rmse.toFixed(1),rmseOuter:initialHull.outerMeta.rmse.toFixed(1),
  adaptiveKnots:initialHull.outerMeta.supportCount,
  adaptiveMiss:initialHull.outerMeta.maxAdaptiveMiss.toFixed(1),
  rz:initialEvaluation.ids.size,extraRz:initialEvaluation.extra2,
  voxels:initialEvaluation.vox.count,extra3d:initialEvaluation.vox.extra,
  upperGap:initialEvaluation.reg.gap,outerRegion:initialEvaluation.reg.outer,
  outliers:initialEvaluation.outside.count,maxOutside:initialEvaluation.outside.max.toFixed(1),
}));
assert.match(getElement("selectedSummary").innerHTML, /722/,
  "the start selection reproduces 722 radial r-z cells");
assert.match(getElement("selectedSummary").innerHTML, /107[.,]400/,
  "the start selection reproduces 107400 rotated voxels");
assert.match(getElement("curveFitDetails").innerHTML, /RMSE=/,
  "the active fit exposes its parameters");
assert.equal((getElement("algorithmComparison").innerHTML.match(/<tr>/g) || []).length, 8,
  "the numeric algorithm comparison includes all seven algorithms");
assert.doesNotMatch(getElement("algorithmComparison").innerHTML, /NaN|Infinity/,
  "fit comparison contains finite metrics");
const defaultComparison = getElement("algorithmComparison").innerHTML;
const startRows = initialRows;
const startPolar = initialPolar;
const rawHull = context.calculateHull(startPolar, {
  innerAlgorithm: "raw", outerAlgorithm: "raw", pad: 0,fixTop:false,fixBottom:false,
});
const oldPolar2d = context.envelope2d(startPolar, 0).size;
const oldPolar3d = context.envelope3d(startPolar, 0).ids.size;
assert.equal(context.estimateCurve2d(rawHull).size, oldPolar2d,
  "raw fitted r-z estimate matches the preserved polar-envelope 2D function");
assert.equal(context.estimateCurve3d(rawHull,
  context.directDistanceBins(context.unionBits(startRows, "direct"))).count, oldPolar3d,
  "raw fitted 3D estimate matches the preserved polar-envelope 3D function");
getElement("innerAlgorithm").value = "baseCircle";
getElement("outerAlgorithm").value = "bezier";
getElement("smoothness").value = "70";
getElement("curvePad").value = "30";
getElement("fixTop").checked = true;
getElement("fixBottom").checked = true;
context.render();
assert.match(getElement("curveFitDetails").innerHTML, /Innen:.*R=/,
  "inner and outer algorithms can be changed independently");
assert.equal(getElement("smoothValue").textContent, "70%", "smoothing control updates the viewer");
assert.equal(getElement("curvePadValue").textContent, "30 mm", "the 30 mm pad updates the viewer");
assert.match(getElement("curveFitDetails").innerHTML, /Unterer Fixpunkt/,
  "optional measured bottom endpoint is displayed");
assert.match(getElement("curveFitDetails").innerHTML, /als Fit-Endbedingung/,
  "Bezier endpoint controls are identified as actual fit constraints");
getElement("outerAlgorithm").value = "baseCircle";
context.render();
assert.match(getElement("curveFitDetails").innerHTML, /nach dem Fit fixiert/,
  "non-spline endpoint controls are identified as post-fit constraints");
getElement("outerAlgorithm").value = "bezier";
getElement("adaptiveTolerance").value = "9";
context.render();
assert.equal(getElement("adaptiveToleranceValue").textContent, "9 mm",
  "adaptive tolerance control is interactive");
getElement("adaptiveTolerance").value = "5";

function selectedIds() {
  return list.rows.filter(x => x.checked).map(x => x.dataset.id).sort();
}
getElement("selectSlowBurst").onclick();
assert.deepEqual(selectedIds(), ["v34_burst_hold_random", "v34_slow_fade_triangle"].sort(),
  "slow-fade quick selection is separate");
getElement("selectSpeedBurst").onclick();
assert.deepEqual(selectedIds(), ["v34_burst_hold_random", "v34_speed_fade_triangle"].sort(),
  "speed-fade quick selection is separate");
getElement("selectBothFadesBurst").onclick();
assert.deepEqual(selectedIds(),
  ["v34_burst_hold_random", "v34_slow_fade_triangle", "v34_speed_fade_triangle"].sort(),
  "combined slow+speed-fade quick selection works");
getElement("selectCoreBursts").onclick();
assert.deepEqual(selectedIds(), ["v31_fast", "v31_slow", "v34_burst_hold_random"].sort(),
  "core+bursts quick selection works");

const synthetic = {lo: Array(90), hi: Array(90), n: Array(90).fill(1)};
for (let i = 0; i < 90; i++) {
  synthetic.lo[i] = 430 - 0.8 * i + 2 * Math.sin(i / 8);
  synthetic.hi[i] = synthetic.lo[i] + 15 + Math.cos(i / 5);
}
const algorithms = ["raw", "baseCircle", "offsetCircle", "spline", "adaptive", "enclosing", "bezier"];
for (const innerAlgorithm of algorithms) {
  for (const outerAlgorithm of algorithms) {
    const name = innerAlgorithm + "/" + outerAlgorithm;
    const fitted = context.calculateHull(synthetic, {
      innerAlgorithm, outerAlgorithm, supportCount: 2,
      smoothing: 0.35, adaptiveTolerance: 5, pad: 30, fixTop: true, fixBottom: true,
    });
    assert.equal(fitted.hasData, true, name + " recognizes measured support");
    assert.ok(fitted.maxDistance <= 500 + 1e-8, name + " respects the L=500 bound");
    for (let i = 0; i < 90; i++) {
      if (Number.isFinite(fitted.inner[i]) && Number.isFinite(fitted.outer[i])) {
        assert.ok(fitted.inner[i] <= fitted.outer[i] + 1e-8, name + " has no curve crossing");
        assert.ok(fitted.outer[i] <= 500 + 1e-8, name + " clips padded outer curve");
      }
    }
  }
}
const splineSupport = context.calculateHull(synthetic, {innerAlgorithm:"spline",outerAlgorithm:"spline",supportCount:2});
assert.equal(splineSupport.innerSupports.length, 4, "two interior spline supports plus endpoints are drawn");
const bezierHandles = context.calculateHull(synthetic, {innerAlgorithm:"bezier",outerAlgorithm:"bezier"});
assert.equal(bezierHandles.innerSupports.length, 2, "the Bezier method exposes its two interior handles");
const freeSpline = context.calculateHull(synthetic, {
  innerAlgorithm:"raw",outerAlgorithm:"spline",supportCount:2,pad:0,fixTop:false,fixBottom:false,
});
const anchoredSpline = context.calculateHull(synthetic, {
  innerAlgorithm:"raw",outerAlgorithm:"spline",supportCount:2,fixTop:true,fixBottom:true,
});
assert.ok(anchoredSpline.outer.some((value, i) => i > 0 && i < 89 &&
  Math.abs(value - freeSpline.outer[i]) > 1e-6),
  "spline boundary conditions change a sample away from the endpoints");
assert.equal(anchoredSpline.anchors.top.index, -0.5, "top endpoint is the true zero-degree axis point");
assert.equal(anchoredSpline.anchors.bottom.index, 89.5, "bottom endpoint is the true 90-degree axis point");
assert.equal(anchoredSpline.anchors.top.mode, "fit", "spline anchors are fit end conditions");
assert.deepEqual(Array.from(context.curvePoint(anchoredSpline.anchors.top.index, 500)), [0, 500],
  "the top endpoint lies exactly on z=L");
assert.ok(Math.abs(context.curvePoint(anchoredSpline.anchors.bottom.index,
  anchoredSpline.anchors.bottom.r)[1]) < 1e-10, "the lower endpoint lies exactly on z=0");
const pathCalls=[];
const pathCtx={save(){},restore(){},setLineDash(){},beginPath(){},stroke(){},
  moveTo(x,y){pathCalls.push(["move",x,y])},lineTo(x,y){pathCalls.push(["line",x,y])}};
context.drawCurvePath(pathCtx,{m:{l:0,t:0},pw:500,ph:500},anchoredSpline.outer,
  "orange",1,[],anchoredSpline.anchors);
assert.ok(pathCalls.some(x=>x[0]==="move"&&Math.abs(x[1])<1e-8&&Math.abs(x[2])<1e-8),
  "the fitted curve starts at the exact top axis point");
assert.ok(pathCalls.some(x=>x[0]==="line"&&Math.abs(x[1]-anchoredSpline.anchors.bottom.r)<1e-8&&Math.abs(x[2]-500)<1e-8),
  "the fitted curve connects to the exact lower axis point");
const freeBezier = context.calculateHull(synthetic, {
  innerAlgorithm:"raw",outerAlgorithm:"bezier",pad:0,fixTop:false,fixBottom:false,
});
const anchoredBezier = context.calculateHull(synthetic, {
  innerAlgorithm:"raw",outerAlgorithm:"bezier",fixTop:true,fixBottom:true,
});
assert.ok(anchoredBezier.outer.some((value, i) => i > 0 && i < 89 &&
  Math.abs(value - freeBezier.outer[i]) > 1e-6),
  "Bezier boundary conditions change an interior sample");
assert.equal(anchoredBezier.anchors.top.mode, "fit", "Bezier anchors are fit end conditions");
const adaptive = context.calculateHull(synthetic, {
  innerAlgorithm:"offsetCircle",outerAlgorithm:"adaptive",supportCount:8,
  adaptiveTolerance:5,fixTop:true,fixBottom:true,
});
assert.ok(adaptive.outerMeta.supportCount <= 12, "adaptive PCHIP respects its maximum interior support count");
assert.ok(Number.isFinite(adaptive.outerMeta.maxAdaptiveMiss), "adaptive residual is reported");
const anchored = context.calculateHull(synthetic, {
  innerAlgorithm: "raw", outerAlgorithm: "raw", pad: 30, fixTop: true, fixBottom: true,
});
assert.ok(Math.abs(anchored.outer[0] - 500) < 1e-8, "top anchor remains exactly at L after padding");
assert.equal(anchored.outer[89], anchored.anchors.bottom.r, "bottom anchor remains exact after padding");
assert.equal(anchored.anchors.top.mode, "posthoc", "raw methods identify post-fit endpoint fixing");
const cellSet = context.estimateCurve2d(anchored);
const voxelSet = context.estimateCurve3d(anchored,
  context.directDistanceBins(new Uint8Array(62500)));
assert.ok(cellSet.size > 0 && voxelSet.count > 0, "2D and 3D estimates use the same fitted envelope");
const projected = context.curveTopProjection(anchored, new Uint8Array(62500));
assert.ok(projected.estimated.some(v => v), "the smoothed 3D estimate has a top-view projection");
assert.equal(context.voxelGridWithinLength(), true, "every eligible 3D voxel center stays inside the L sphere");
const empty = context.calculateHull(context.selectedPolar([]), {
  innerAlgorithm: "spline", outerAlgorithm: "enclosing", pad: 30, fixTop: true, fixBottom: true,
});
assert.equal(empty.hasData, false, "empty selection does not invent an endpoint or contour");
assert.equal(context.estimateCurve2d(empty).size, 0, "empty selection has no 2D estimate");
assert.equal(context.estimateCurve3d(empty, context.directDistanceBins(new Uint8Array(62500))).count, 0,
  "empty selection has no 3D estimate");
assert.equal(context.curveTopProjection(empty, new Uint8Array(62500)).estimated.some(v => v), false,
  "empty selection has no smoothed top-view voxels");
getElement("selectNone").onclick();
assert.match(getElement("curveSummary").innerHTML, /0/);
assert.match(getElement("curveFitDetails").innerHTML, /keine Messpunkte/,
  "empty UI selection leaves the fit blank");
assert.match(getElement("algorithmComparison").innerHTML, /— \/ —/,
  "empty selection does not report fabricated zero-error fits");

const rows = [];
for (const tr of defaultComparison.matchAll(/<tr><td>([^<]+)<\/td><td>([^<]+)<\/td><td>([^<]+)<\/td><td>([^<]+)<\/td><td>([^<]+)<\/td><td>([^<]+)<\/td><td>([^<]+)<\/td><td>([^<]+)<\/td><\/tr>/g)) {
  rows.push({algorithm: tr[1], rmse: tr[2], rz: tr[3], extraRz: tr[4], voxels: tr[5], extra3d: tr[6], outside: tr[7], adaptiveMiss: tr[8]});
}
assert.equal(rows.length, 7, "all algorithms have numeric rows for the start selection");
const adaptiveDefaultRow = rows.find(row => row.algorithm.startsWith("Adaptiver PCHIP"));
assert.deepEqual(adaptiveDefaultRow, {
  algorithm:"Adaptiver PCHIP · Extremstützen",rmse:"9.3 / 23.9",rz:"933",extraRz:"211",
  voxels:"140.616",extra3d:"139.242",outside:"0",adaptiveMiss:"0.1",
}, "the initial adaptive hull counts and residual are reproducible");
const mixed = context.evaluateCurve(startPolar, startRows, {
  innerAlgorithm:"offsetCircle",outerAlgorithm:"adaptive",supportCount:8,
  smoothing:0.35,adaptiveTolerance:5,pad:0,fixTop:false,fixBottom:false,
}, context.directDistanceBins(context.unionBits(startRows,"direct")),
context.unionBits(startRows,"fold"),context.unionBits(startRows,"direct"));
let innerOutside=0,outerOutside=0;
for(let i=0;i<90;i++)if(startPolar.n[i]>0){
  if(startPolar.lo[i]<mixed.fitted.inner[i]-1e-7)innerOutside++;
  if(startPolar.hi[i]>mixed.fitted.outer[i]+1e-7)outerOutside++;
}
console.log("Innen Versatzkreis + außen adaptiver PCHIP · " + JSON.stringify({
  rmseInner:mixed.fitted.innerMeta.rmse.toFixed(1),
  rmseOuter:mixed.fitted.outerMeta.rmse.toFixed(1),
  adaptiveSupports:mixed.fitted.outerMeta.supportCount,
  residual:mixed.fitted.outerMeta.maxAdaptiveMiss.toFixed(1),
  rz:mixed.ids.size,extraRz:mixed.extra2,voxels:mixed.vox.count,extra3d:mixed.vox.extra,
  outside:mixed.outside.count,innerOutside,outerOutside,maxOutside:mixed.outside.max.toFixed(1),
  upperGap:mixed.reg.gap,outerRegion:mixed.reg.outer,
}));
console.log("V3.4 envelope runtime checks passed · default algorithms " + JSON.stringify(rows));
console.log("initial adaptive knots", initialHull.outerMeta.supportCount,
  "· remaining miss", initialHull.outerMeta.maxAdaptiveMiss.toFixed(1), "mm");

