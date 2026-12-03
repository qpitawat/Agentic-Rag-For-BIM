import * as OBC from "@thatopen/components";
import * as FRAGS from "@thatopen/fragments";
import * as THREE from "three";
import fragWorkerUrl from "@thatopen/fragments/worker?url";
import IfcWorker from "./ifc-worker?worker";
import { cache } from "./cache";

const BLUE = new THREE.Color("#2563eb");
const GHOST: FRAGS.MaterialDefinition = {
  color: new THREE.Color("#c9d3df"), opacity: 0.12, transparent: true, renderedFaces: FRAGS.RenderedFaces.ONE,
};
const HIGHLIGHT: FRAGS.MaterialDefinition = {
  color: BLUE, opacity: 1, transparent: false, renderedFaces: FRAGS.RenderedFaces.TWO,
};

type World = OBC.SimpleWorld<OBC.SimpleScene, OBC.OrthoPerspectiveCamera, OBC.SimpleRenderer>;

export class Viewer {
  private components = new OBC.Components();
  private world!: World;
  private fragments!: OBC.FragmentsManager;
  model: FRAGS.FragmentsModel | null = null;
  private storeyItems = new Map<string, number[]>();
  onPick: (globalId: string | null) => void = () => undefined;

  constructor(private container: HTMLElement) {}

  async init() {
    const worlds = this.components.get(OBC.Worlds);
    this.world = worlds.create<OBC.SimpleScene, OBC.OrthoPerspectiveCamera, OBC.SimpleRenderer>();
    this.world.scene = new OBC.SimpleScene(this.components);
    this.world.scene.setup({ backgroundColor: new THREE.Color("#f4f7fb") });
    this.world.renderer = new OBC.SimpleRenderer(this.components, this.container);
    this.world.camera = new OBC.OrthoPerspectiveCamera(this.components);
    await this.world.camera.controls.setLookAt(30, 25, 30, 0, 0, 0);
    this.components.init();

    this.fragments = this.components.get(OBC.FragmentsManager);
    this.fragments.init(fragWorkerUrl);
    this.world.camera.controls.addEventListener("update", () => this.fragments.core.update());
    this.fragments.list.onItemSet.add(({ value: model }) => {
      model.useCamera(this.world.camera.three);
      this.world.scene.three.add(model.object);
      this.fragments.core.update(true);
    });
    this.listenForClicks();
  }

  // load from the browser cache, or convert the IFC once and cache the result
  async show(id: string, getIfc: () => Promise<Uint8Array>, onProgress: (text: string, pct: number) => void) {
    await this.unload();
    let frag = await cache.get<Uint8Array>(cache.fragKey(id));
    if (!frag) {
      onProgress("Downloading IFC", 0);
      const ifc = await getIfc();
      onProgress("Converting IFC to fragments", 0);
      frag = await convert(ifc, (p) => onProgress("Converting IFC to fragments", p));
      await cache.set(cache.fragKey(id), frag);
    }
    onProgress("Loading model", 1);
    this.model = await this.fragments.core.load(frag, { modelId: id });
    await this.indexStoreys();
    await this.fit();
  }

  async unload() {
    this.storeyItems.clear();
    if (this.model) {
      await this.fragments.core.disposeModel(this.model.modelId);
      this.model = null;
    }
  }

  storeys(): string[] {
    return [...this.storeyItems.keys()];
  }

  async fit() {
    if (!this.model) return;
    await this.world.camera.controls.fitToBox(this.model.box, true, padding());
  }

  async localIds(globalIds: string[]): Promise<number[]> {
    if (!this.model || !globalIds.length) return [];
    const ids = await this.model.getLocalIdsByGuids(globalIds);
    return ids.filter((x): x is number => x !== null);
  }

  // blue for the evidence, ghost for everything else, camera on the evidence
  async highlight(globalIds: string[]) {
    if (!this.model) return;
    const ids = await this.localIds(globalIds);
    await this.model.resetHighlight();
    if (!ids.length) {
      await this.fragments.core.update(true);
      return;
    }
    await this.model.highlight(undefined, GHOST);
    await this.model.highlight(ids, HIGHLIGHT);
    await this.fragments.core.update(true);
    await this.fitTo(ids);
  }

  async focus(globalId: string) {
    if (!this.model) return;
    const ids = await this.localIds([globalId]);
    if (!ids.length) return;
    await this.model.resetHighlight();
    await this.model.highlight(undefined, GHOST);
    await this.model.highlight(ids, HIGHLIGHT);
    await this.fragments.core.update(true);
    await this.fitTo(ids);
  }

  async clear() {
    if (!this.model) return;
    await this.model.resetHighlight();
    await this.fragments.core.update(true);
  }

  async filterStorey(name: string | null) {
    if (!this.model) return;
    if (!name) {
      await this.model.resetVisible();
    } else {
      await this.model.setVisible(undefined, false);
      await this.model.setVisible(this.storeyItems.get(name) ?? [], true);
    }
    await this.fragments.core.update(true);
  }

  private async fitTo(ids: number[]) {
    if (!this.model || !ids.length) return;
    const box = await this.model.getMergedBox(ids);
    if (box.isEmpty()) return;
    // a single small element: grow the box so the camera does not end up inside it
    const size = box.getSize(new THREE.Vector3()).length();
    if (size < 2) box.expandByScalar(1.5);
    await this.world.camera.controls.fitToBox(box, true, padding());
  }

  // storey name -> every item under it in the spatial tree
  private async indexStoreys() {
    if (!this.model) return;
    const tree = await this.model.getSpatialStructure();
    const storeys: FRAGS.SpatialTreeItem[] = [];
    // the tree has a category node ("IFCBUILDINGSTOREY") whose children are the storey items
    const walk = (n: FRAGS.SpatialTreeItem) => {
      if (n.category === "IFCBUILDINGSTOREY") storeys.push(...(n.children ?? []).filter((c) => c.localId !== null));
      else n.children?.forEach(walk);
    };
    walk(tree);
    const data = await this.model.getItemsData(storeys.map((s) => s.localId as number));
    storeys.forEach((s, i) => {
      const ids: number[] = [];
      const collect = (n: FRAGS.SpatialTreeItem) => {
        if (n.localId !== null) ids.push(n.localId);
        n.children?.forEach(collect);
      };
      collect(s);
      const nameAttr = (data[i] as Record<string, any>)?.Name;
      const name = String(nameAttr?.value ?? `Storey ${i + 1}`);
      this.storeyItems.set(name, ids);
    });
  }

  private listenForClicks() {
    const caster = this.components.get(OBC.Raycasters).get(this.world);
    let down = { x: 0, y: 0 };
    this.container.addEventListener("pointerdown", (e) => (down = { x: e.clientX, y: e.clientY }));
    this.container.addEventListener("pointerup", async (e) => {
      if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4 || !this.model) return; // a drag, not a click
      const hit = (await caster.castRay()) as any;
      if (!hit || hit.localId === undefined) return this.onPick(null);
      const [gid] = await this.model.getGuidsByLocalIds([hit.localId]);
      this.onPick(gid ?? null);
    });
  }
}

function padding() {
  return { paddingTop: 0.6, paddingBottom: 0.6, paddingLeft: 0.6, paddingRight: 0.6 };
}

function convert(bytes: Uint8Array, onProgress: (p: number) => void): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const worker = new IfcWorker();
    worker.onmessage = (e) => {
      if (e.data.type === "progress") onProgress(e.data.progress);
      else {
        worker.terminate();
        if (e.data.type === "done") resolve(e.data.buffer);
        else reject(new Error(e.data.message));
      }
    };
    worker.postMessage({ bytes, wasmPath: `${location.origin}/web-ifc/` }, [bytes.buffer]);
  });
}
