// Bundles robots-page.ts, opens it in Chrome and keeps what it posts.   node replay_models/bake.mjs <raw folder> [2026-4414,2025-581,...]
import http from "node:http"; import fs from "node:fs"; import path from "node:path"; import os from "node:os"; import { spawn, execSync } from "node:child_process";
import { build } from "esbuild";
const [out, only] = process.argv.slice(2), root = path.resolve("."); fs.mkdirSync(out, { recursive: true });
const r = await build({ entryPoints: ["replay_models/robots-page.ts"], bundle: true, format: "esm", write: false, outdir: "out", target: "es2022", splitting: false, logLevel: "error",
  alias: { "@engine": path.join(root, "src/engine"), "@seasons": path.join(root, "src/seasons"), "@dimforge/rapier3d-compat": path.join(root, "node_modules/@dimforge/rapier3d-simd-compat") },
  define: { "import.meta.env": JSON.stringify({ BASE_URL: "/", DEV: false }) }, loader: { ".png": "dataurl", ".glb": "empty" } });
const js = r.outputFiles[0].contents; let end; const done = new Promise((f) => (end = f));
const srv = http.createServer((q, a) => {
  const u = decodeURIComponent(new URL(q.url, "http://x").pathname);
  if (q.method === "POST") { const b = []; q.on("data", (d) => b.push(d)); q.on("end", () => { const x = Buffer.concat(b); a.end(); if (u === "/log") console.log(x.toString()); else if (u === "/done") end(); else { fs.writeFileSync(path.join(out, path.basename(u) + ".raw"), x); console.log(path.basename(u), (x.length / 1e6).toFixed(1), "MB"); } }); return; }
  if (u === "/") { a.setHeader("content-type", "text/html"); return a.end('<!doctype html><body><script type="module" src="/page.js"></script>'); }
  if (u === "/page.js") { a.setHeader("content-type", "text/javascript"); return a.end(js); }
  const f = path.join(root, "public", u); if (!f.startsWith(path.join(root, "public")) || !fs.existsSync(f)) { a.statusCode = 404; return a.end(); } fs.createReadStream(f).pipe(a);
}).listen(0, "127.0.0.1", () => {
  const prof = fs.mkdtempSync(path.join(os.tmpdir(), "bake-")), exe = ["C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/usr/bin/google-chrome"].find((p) => fs.existsSync(p));
  const c = spawn(exe, ["--headless=new", `--user-data-dir=${prof}`, "--no-first-run", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--js-flags=--max-old-space-size=8000", `http://127.0.0.1:${srv.address().port}/${only ? "?only=" + only : ""}`], { stdio: "ignore" });
  const kill = () => { try { process.platform === "win32" ? execSync(`taskkill /T /F /PID ${c.pid}`, { stdio: "ignore" }) : c.kill(); } catch {} setTimeout(() => { try { fs.rmSync(prof, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 }); } catch {} process.exit(0); }, 1500); };
  done.then(kill); setTimeout(() => { console.log("gave up"); kill(); }, 1500000);
});
