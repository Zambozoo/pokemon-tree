// Run the emitted page's script under a DOM stub and exercise both views.
//   node tests/run_page.js path/to/tree.html
const fs = require("fs");
const vm = require("vm");
const { install } = require("./dom_stub");

const html = fs.readFileSync(process.argv[2], "utf8");
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const payload = JSON.parse(
  html.match(/^const DATA = (.*);$/m)[1].replace(/\\u003c/g, "<")
);

const env = install();
const sandbox = vm.createContext({ ...env, console, Math, JSON });
vm.runInContext(source, sandbox, { filename: "page.js" });

const id = (name) => env.registry.get(name);
const fail = [];

function check(label, ok) {
  console.log(`${ok ? "ok  " : "FAIL"} ${label}`);
  if (!ok) fail.push(label);
}

// Init must have completed: everything after setView() only runs if it did not throw.
check("branch path is drawn", (id("branches").getAttribute("d") || "").length > 0);
check("sprites are placed", id("sprites").children.length > 0);
check("scene has a transform", !!id("scene").getAttribute("transform"));
check("radial button is marked active", id("btn-radial").classList.contains("on"));
check("wheel handler is attached", (id("stage").listeners.wheel || []).length === 1);
check(
  "pointermove handler is attached",
  (id("stage").listeners.pointermove || []).length === 1
);

const transform = () => id("scene").getAttribute("transform");
check("transform is finite", !/NaN|Infinity|undefined/.test(transform()));

// Zoom: a wheel event must change the transform.
const before = transform();
env.registry.get("stage").listeners.wheel[0]({
  preventDefault() {}, deltaY: -240, clientX: 700, clientY: 450,
});
check("wheel changes the transform", transform() !== before);
check("transform is still finite", !/NaN|Infinity|undefined/.test(transform()));

// Hover: a pointermove over a leaf must stroke the lineage.
const move = id("stage").listeners.pointermove[0];
let highlighted = false;
for (let i = 0; i < 720 && !highlighted; i++) {
  const a = (i / 720) * Math.PI * 2;
  const m = transform().match(/translate\(([-\d.]+),([-\d.]+)\) scale\(([-\d.e]+)\)/);
  const [tx, ty, k] = [+m[1], +m[2], +m[3]];
  const r = payload.rim * 0.95;  // out near the tips, inside pick()'s dead zone
  move({ clientX: r * Math.cos(a) * k + tx, clientY: r * Math.sin(a) * k + ty });
  if ((id("lineage").getAttribute("d") || "").length > 0) highlighted = true;
}
check("hovering a leaf strokes its lineage", highlighted);
check("tooltip is shown on hover", id("tip").style.display === "block");

// Switching views must redraw and move the active marker.
const radialBranches = id("branches").getAttribute("d");
id("btn-rect").onclick();
check("rectangular button becomes active", id("btn-rect").classList.contains("on"));
check("radial button becomes inactive", !id("btn-radial").classList.contains("on"));
check("branches are redrawn", id("branches").getAttribute("d") !== radialBranches);
check("sprites are repositioned", id("sprites").children.length > 0);
check(
  "rectangular transform is finite",
  !/NaN|Infinity|undefined/.test(transform())
);

id("btn-radial").onclick();
check("switching back restores radial", id("btn-radial").classList.contains("on"));
check("branches are restored", id("branches").getAttribute("d") === radialBranches);

process.exit(fail.length ? 1 : 0);
