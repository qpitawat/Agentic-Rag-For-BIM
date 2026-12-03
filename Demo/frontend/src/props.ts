import type { Element } from "./api";
import { $, clear, h } from "./dom";

const MAX_PSETS = 6;

// small panel with the clicked element's properties
export function showProps(el: Element | null, globalId: string | null) {
  const root = $("props");
  if (!globalId) {
    root.classList.add("hidden");
    return;
  }
  root.classList.remove("hidden");
  const close = h("button.ghost.close", { onclick: () => root.classList.add("hidden") }, "✕");
  if (!el) {
    clear(root, close, h("h3", {}, "Element"), h("dl", {}, h("dt", {}, "GlobalId"), h("dd", {}, globalId)),
      h("div.more", {}, "Not in the extracted data (for example an opening or a spatial element)."));
    return;
  }
  const psets = Object.entries(el.psets).slice(0, MAX_PSETS);
  clear(root, close,
    h("h3", {}, el.name || "(no name)"),
    h("dl", {},
      h("dt", {}, "Type"), h("dd", {}, el.ifc_type),
      h("dt", {}, "Storey"), h("dd", {}, el.storey ?? "–"),
      el.tag && h("dt", {}, "Tag"), el.tag && h("dd", {}, el.tag),
      h("dt", {}, "GlobalId"), h("dd", {}, el.global_id)),
    ...psets.flatMap(([name, values]) => [
      h("div.pset", {}, name),
      h("dl", {}, ...Object.entries(values).slice(0, 8).flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
    ]));
}
