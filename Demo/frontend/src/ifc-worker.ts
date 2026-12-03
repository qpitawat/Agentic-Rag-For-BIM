// IFC -> fragments conversion, off the main thread so the page stays responsive
import * as FRAGS from "@thatopen/fragments";

self.onmessage = async (e: MessageEvent<{ bytes: Uint8Array; wasmPath: string }>) => {
  try {
    const importer = new FRAGS.IfcImporter();
    importer.wasm = { path: e.data.wasmPath, absolute: true };
    const out = await importer.process({
      bytes: e.data.bytes,
      progressCallback: (progress: number) => self.postMessage({ type: "progress", progress }),
    });
    self.postMessage({ type: "done", buffer: out }, { transfer: [out.buffer] });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
};
