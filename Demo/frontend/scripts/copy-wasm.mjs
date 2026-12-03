// web-ifc needs its .wasm files served next to the app
import { copyFileSync, mkdirSync } from "node:fs";

mkdirSync("public/web-ifc", { recursive: true });
for (const f of ["web-ifc.wasm", "web-ifc-mt.wasm"]) {
  copyFileSync(`node_modules/web-ifc/${f}`, `public/web-ifc/${f}`);
}
console.log("copied web-ifc wasm to public/web-ifc");
