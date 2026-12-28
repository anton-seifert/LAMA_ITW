// Runtime check for the self-contained comparison card. Run with Node and the
// locally generated HTML path; no browser or npm package is required.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const card = process.argv[2] ||
  "logs/conti/experiments/sweep-v3.3-intervals-20261228/gesamtvergleich.html";
const html = fs.readFileSync(card, "utf8");
const match = html.match(/<script>([\s\S]*?)<\/script>/);
assert.ok(match, "self-contained card has an inline script");
assert.match(match[1], /scale=Math\.min\(availW\/xspan,availH\/zspan\)/,
  "r-z and signed XZ plots keep equal millimeters per screen unit");
assert.match(match[1], /side=Math\.min\(availW,availH\)/,
  "top view keeps equal x and y scale");

const noOp = () => {};
const canvasContext = new Proxy({}, {
  get: (_target, key) => key === "measureText" ? () => ({ width: 0 }) : noOp,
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
      const input = { dataset: { id: found[1] }, checked: Boolean(found[2]) };
      list.rows.push(input);
      inputs.set(found[1], input);
    }
  },
};
function getElement(id) {
  if (!elements.has(id)) {
    elements.set(id, {
      id, innerHTML: "", checked: id === "showHull", value: id === "pad" ? "0" : "",
      addEventListener: noOp, width: id === "top" ? 1000 : 720,
      height: id === "top" ? 560 : 540, getContext: () => canvasContext,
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
const context = vm.createContext({ document, atob: globalThis.atob, Uint8Array, Math,
  Number, Array, Set, Map, JSON, console });
vm.runInContext(match[1], context);

if (card.includes("v3.4-patterns")) {
  assert.equal(list.rows.length, 113, "all 41 historical and 72 V3.4 rows remain selectable");
  assert.ok(inputs.has("v34_burst_hold_random_20261231"), "individual V3.4 seeds are selectable");
  assert.doesNotMatch(html, /V1 ·|V1 0,01/, "the mismatched 0.01 N·m V1 model is excluded");
}

assert.match(getElement("historicalCheck").innerHTML, /105[.,]320/,
  "historical slow+fast+random_2d rotation reproduces 105320");
assert.match(getElement("selectedSummary").innerHTML, /104[.,]544/,
  "default slow+fast selection reproduces 104544 after deduplication");
assert.match(getElement("selectedSummary").innerHTML, /17 \/ 48/,
  "default slow+fast selection shows its upper-gap count");
inputs.get("v31_old_random").checked = true;
context.render();
assert.match(getElement("selectedSummary").innerHTML, /105[.,]320/,
  "checking old random updates the selected union to 105320");
assert.match(getElement("selectedSummary").innerHTML, /30 \/ 48/,
  "checking old random updates the deduplicated gap count");
getElement("selectAll").onclick();
assert.equal(getElement("selectedSummary").innerHTML, getElement("allSummary").innerHTML,
  "select all agrees with the all-series union");
getElement("selectNone").onclick();
const emptyHullValues = [...getElement("hullSummary").innerHTML.matchAll(/<b>(.*?)<\/b>/g)]
  .map(value => value[1].replace(/\s*mm$/i, "").replace(/\s*\/\s*48$/, ""));
assert.ok(emptyHullValues.length >= 4 && emptyHullValues.every(value => value === "0"),
  `empty selection leaves all polar hull estimates empty: ${emptyHullValues.join(",")}`);
getElement("selectAll").onclick();
getElement("pad").value = "10";
context.render();
assert.equal(getElement("padValue").textContent, "10 mm", "hull distance slider updates the view");
assert.match(getElement("hullSummary").innerHTML, /Hüllenzellen · 3D/,
  "3D hull estimate is shown separately from measured voxels");
console.log("Comparison card runtime checks passed");
