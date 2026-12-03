import { api, type Manifest } from "./api";
import { cached } from "./cache";
import { $, clear, h } from "./dom";
import { openUpload } from "./upload";

const STATUS_TEXT: Record<string, string> = {
  ingesting: "ingesting", awaiting_confirmation: "graph ready, not embedded", embedding: "embedding",
  ready: "ready", failed: "failed",
};

export class Library {
  private root = $("library");
  private list = h("div.lib-list");
  models: Manifest[] = [];
  selected: string | null = null;
  onSelect: (m: Manifest) => void = () => undefined;

  constructor() {
    const toggle = h("button.ghost", { title: "Collapse sidebar", onclick: () => $("app").classList.toggle("collapsed") }, "☰");
    const input = h("input", { type: "file", accept: ".ifc", class: "hidden",
      onchange: () => input.files?.[0] && this.upload(input.files[0]) }) as HTMLInputElement;
    const drop = h("div.drop", {}, "Drop an .ifc file here",
      h("button.primary", { onclick: () => input.click() }, "Upload IFC"), input);
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      drop.classList.remove("over");
      const f = (e as DragEvent).dataTransfer?.files?.[0];
      if (f) this.upload(f);
    });
    clear(this.root, h("div.lib-head", {}, h("h1", {}, "Models"), toggle), this.list, drop);
    clear(this.list, h("div.skeleton.sk-item"), h("div.skeleton.sk-item"));
  }

  async refresh() {
    try {
      this.models = await cached("models", api.models);
    } catch {
      this.models = [];
    }
    this.render();
    return this.models;
  }

  render() {
    if (!this.models.length) {
      clear(this.list, h("div.more", {}, "No models yet. Upload an IFC file to start."));
      return;
    }
    clear(this.list, ...this.models.map((m) =>
      h("div.lib-item", { class: m.workspace_id === this.selected ? "active" : "", onclick: () => this.select(m) },
        h("div.name", { title: m.filename }, m.name || m.filename),
        h("div.meta", {}, `${m.elements} elements · ${m.storeys.length} storeys`),
        h("div.status", { class: m.status }, STATUS_TEXT[m.status] ?? m.status))));
  }

  select(m: Manifest) {
    this.selected = m.workspace_id;
    this.render();
    this.onSelect(m);
  }

  update(m: Manifest) {
    const i = this.models.findIndex((x) => x.workspace_id === m.workspace_id);
    if (i >= 0) this.models[i] = m;
    else this.models.unshift(m);
    this.render();
  }

  private upload(file: File) {
    openUpload(file, (m) => this.update(m), (m) => this.select(m));
  }
}
