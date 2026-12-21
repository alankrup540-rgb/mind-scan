// Checks the JavaScript brain on the exam. node tools/test_engine.cjs
const fs = require("fs"), E = require("../src/engine.js"), d = JSON.parse(fs.readFileSync(__dirname + "/../src/data.json"));
const b = fs.readFileSync(__dirname + "/../model/mathllm.bin"), B = new E.Brain(E.loadModel(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)));
const run = (name, f) => { B.headCut.fill(0); B.neuCut.fill(0); f(); const s = Array(11).fill(0); for (const [k, p, a] of d.exam) s[k] += B.check(p, a); console.log(name.padEnd(12), d.kinds.map((k, i) => k + " " + Math.round(s[i] / .4)).join("  ")); };
const t = Date.now(), w = process.argv[2];
if (!w || w == "ok") run("intact", () => 0); if (!w || w == "solve") run("no L4H7", () => B.headCut[3 * 8 + 6] = 1);
if (!w || w == "logs") run("no L2H6", () => B.headCut[8 + 5] = 1); if (!w || w == "div") run("no 5 neurons", () => d.div5.forEach(n => B.neuCut[n] = 1));
if (!w || w == "ok") for (const q of ["7x-4=24 x=", "3x+5=20 x=", "12*34=", "sq 12.5=", "ln 7.30=", "355/113="]) { B.headCut.fill(0); const a = B.ask(q); B.headCut[30] = 1; console.log(q, a, "| without L4H7:", B.ask(q)); }
console.log((Date.now() - t) / 1000 + "s");
