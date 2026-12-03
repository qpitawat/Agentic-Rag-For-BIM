import "@fontsource/noto-sans-thai/400.css";
import "@fontsource/noto-sans-thai/600.css";
import "./style.css";
import { api, type Element, type Manifest } from "./api";
import { cached } from "./cache";
import { Chat } from "./chat";
import { $, clear, h } from "./dom";
import { Library } from "./library";
import { showProps } from "./props";
import { openUpload } from "./upload";
import { Viewer } from "./viewer";

const viewer = new Viewer($("viewer"));
const library = new Library();
const chat = new Chat(viewer);
let elements: Record<string, Element> = {};
let current: Manifest | null = null;
let loadToken = 0;

function loading(text: string | null, pct = 0) {
  const el = $("viewer-loading");
  if (text === null) return el.classList.add("hidden");
  el.classList.remove("hidden");
  clear(el, h("div", {}, text), h("div.bar", {}, h("div", { style: `width:${Math.round(pct * 100)}%` })));
}

function toolbar() {
  const m = current;
  const storeys = h("select", { title: "Show one storey", disabled: !m,
    onchange: (e: Event) => viewer.filterStorey((e.target as HTMLSelectElement).value || null) },
  h("option", { value: "" }, "All storeys"), ...byElevation(viewer.storeys(), m).map((s) => h("option", { value: s }, s)));
  clear($("viewer-toolbar"),
    h("div.title", {}, m ? m.name || m.filename : "No model selected"),
    m && !m.vector_ready && m.status === "awaiting_confirmation" &&
      h("button", { title: "Build the vector store (paid embedding calls)",
        onclick: () => openUpload(m, (x) => { library.update(x); if (x.workspace_id === current?.workspace_id) select(x, false); },
          (x) => select(x, false)) }, "Embed…"),
    storeys,
    h("button", { disabled: !m, onclick: () => viewer.fit() }, "Fit model"),
    h("button", { disabled: !m, onclick: () => { viewer.clear(); document.querySelectorAll(".chip.focus").forEach((c) => c.classList.remove("focus")); } },
      "Clear highlight"),
    m && h("button.ghost", { title: "Delete this demo model", onclick: () => remove(m) }, "Delete"));
}

// lowest storey first, using the elevations from the backend
function byElevation(names: string[], m: Manifest | null): string[] {
  const order = new Map((m?.storeys ?? []).map((st, i) => [st.name, i]));
  return [...names].sort((x, y) => (order.get(x) ?? 99) - (order.get(y) ?? 99));
}

async function select(m: Manifest, reloadModel = true) {
  current = m;
  chat.setModel(m);
  toolbar();
  if (!reloadModel) return;
  const token = ++loadToken;
  $("viewer-empty").classList.add("hidden");
  showProps(null, null);
  try {
    elements = await cached(`elements:${m.workspace_id}`, () => api.elements(m.workspace_id));
    await viewer.show(m.workspace_id, () => api.ifc(m.workspace_id), (text, pct) => token === loadToken && loading(text, pct));
  } catch (err) {
    if (token === loadToken) loading(`Could not load the model: ${(err as Error).message}`);
    return;
  }
  if (token !== loadToken) return;
  loading(null);
  toolbar();
}

async function remove(m: Manifest) {
  if (!confirm(`Delete ${m.name || m.filename}? This removes its graph, vector store and files.`)) return;
  try {
    await api.remove(m.workspace_id);
  } catch (err) {
    return alert((err as Error).message);
  }
  current = null;
  await viewer.unload();
  chat.setModel(null);
  $("viewer-empty").classList.remove("hidden");
  library.selected = null;
  await library.refresh();
  toolbar();
}

async function start() {
  toolbar();
  await viewer.init();
  viewer.onPick = (gid) => showProps(gid ? elements[gid] ?? null : null, gid);
  library.onSelect = (m) => select(m);
  const models = await library.refresh();
  const last = localStorage.getItem("lastModel");
  const first = models.find((m) => m.workspace_id === last) ?? models.find((m) => m.status !== "failed");
  if (first) library.select(first);
  library.onSelect = (m) => { localStorage.setItem("lastModel", m.workspace_id); select(m); };
}

// chat history used to be kept in localStorage; drop what older versions left there
Object.keys(localStorage).filter((k) => k.startsWith("chat:")).forEach((k) => localStorage.removeItem(k));
start();
if (import.meta.env.DEV) (window as any).demoViewer = viewer; // for the UI check script

// keep the sidebar status fresh while something runs in the background
setInterval(async () => {
  if (!library.models.some((m) => m.status === "ingesting" || m.status === "embedding")) return;
  const before = current?.status;
  await library.refresh();
  const now = library.models.find((m) => m.workspace_id === current?.workspace_id);
  if (now && now.status !== before) select(now, false);
}, 4000);
