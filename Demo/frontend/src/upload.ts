import { api, type Estimate, type Manifest, type ProgressEvent } from "./api";
import { $, clear, h } from "./dom";

const STEPS = [
  { key: "parse", label: "Parsing IFC" },
  { key: "graph", label: "Building graph" },
  { key: "embed", label: "Embedding chunks" },
  { key: "ready", label: "Ready" },
];

// upload dialog: live steps, and a confirm button before the paid embedding step.
// Also opened for a model that is in the graph but not embedded yet.
export function openUpload(source: File | Manifest, onUpdate: (m: Manifest) => void, onDone: (m: Manifest) => void) {
  const file = source instanceof File ? source : null;
  const title = file ? file.name : (source as Manifest).filename;
  const root = $("modal-root");
  const state: Record<string, { state: string; msg: string }> = {};
  let estimate: Estimate | null = null;
  let manifest: Manifest | null = null;
  let stop: (() => void) | null = null;
  let error = "";

  const close = () => { stop?.(); clear(root); };

  const render = () => {
    const items = STEPS.map((s) => {
      const st = state[s.key] ?? { state: "", msg: "" };
      return h("li", { class: st.state },
        h("span.dot", {}, st.state === "done" ? "✓" : st.state === "failed" ? "!" : ""),
        h("div", {}, h("div", {}, s.label), st.msg && h("div.msg", {}, st.msg)));
    });
    const waiting = estimate && state.embed?.state !== "running" && state.embed?.state !== "done";
    const est = waiting && estimate ? h("div.estimate", {},
      h("div", {}, h("b", {}, `${manifest?.elements ?? "?"} elements`), ` → ${estimate.embedding_calls} embedding calls`),
      h("div", {}, `about ${estimate.est_tokens.toLocaleString()} tokens with ${estimate.embedding_model}`),
      !estimate.allowed && h("div.error", {}, `Over the limit of ${estimate.max_chunks} chunks; embedding is disabled.`))
      : null;
    const actions = h("div.actions", {},
      waiting && h("button", { onclick: () => { manifest && onDone(manifest); close(); } }, "Skip (graph only)"),
      waiting && h("button.primary", { disabled: !estimate?.allowed, onclick: confirm }, "Embed now"),
      !waiting && h("button", { onclick: close }, state.ready?.state === "done" || error ? "Close" : "Hide"));
    clear(root, h("div.modal-back", {}, h("div.modal", {},
      h("h2", {}, file ? "Adding model" : "Embed model"), h("div.sub", {}, title),
      h("ul.steps", {}, ...items), est, error && h("p.error", {}, error), actions)));
  };

  const onEvent = (e: ProgressEvent) => {
    if (e.step === "status") {
      if (e.manifest) { manifest = e.manifest; onUpdate(e.manifest); }
      if (e.state === "ready") { state.ready = { state: "done", msg: "" }; manifest && onDone(manifest); }
      render();
      return;
    }
    if (e.step === "confirm") {
      estimate = e.estimate ?? null;
      state.embed = { state: "waiting", msg: "Waiting for your OK (costs money)" };
    } else {
      const msg = e.total ? `${e.done ?? 0} / ${e.total}` : e.message;
      state[e.step] = { state: e.state, msg };
    }
    if (e.state === "failed") error = e.message;
    if ((e.state === "done" || e.state === "failed") && manifest) {
      api.model(manifest.workspace_id).then((m) => { manifest = m; onUpdate(m); }).catch(() => undefined);
    }
    if (e.step === "ready" && e.state === "done") {
      api.model(manifest!.workspace_id).then((m) => { manifest = m; onUpdate(m); onDone(m); });
    }
    render();
  };

  async function confirm() {
    if (!manifest) return;
    try {
      manifest = await api.embed(manifest.workspace_id);
      onUpdate(manifest);
      state.embed = { state: "running", msg: "Starting" };
      if (!stop) stop = api.progress(manifest.workspace_id, onEvent);
      render();
    } catch (err) {
      error = String((err as Error).message);
      render();
    }
  }

  const start = (m: Manifest) => {
    manifest = m;
    onUpdate(m);
    if (m.status === "ready") {
      for (const s of STEPS) state[s.key] = { state: "done", msg: "" };
      state.parse.msg = "Already uploaded";
      render();
      return;
    }
    if (m.status === "awaiting_confirmation") {
      state.parse = { state: "done", msg: `${m.elements} elements, ${m.storeys.length} storeys` };
      state.graph = { state: "done", msg: "Already in Neo4j" };
      onEvent({ step: "confirm", state: "waiting", message: "", estimate: m.estimate });
      return;
    }
    stop = api.progress(m.workspace_id, onEvent);
  };

  if (!file) {
    start(source as Manifest);
    return;
  }
  state.parse = { state: "running", msg: `${(file.size / 1e6).toFixed(1)} MB` };
  render();
  api.upload(file).then(start).catch((err) => {
    state.parse = { state: "failed", msg: "" };
    error = String((err as Error).message);
    render();
  });
}
