import { api, type Answer, type DemoQuestion, type Manifest, type Mode } from "./api";
import { cached } from "./cache";
import { $, clear, h } from "./dom";
import { replay } from "./replay";
import type { Viewer } from "./viewer";

const MODES: [Mode, string][] = [["hybrid", "Hybrid"], ["graph", "Graph"], ["vector", "Vector"], ["router", "LLM router"]];
const MAX_CHIPS = 12;

export class Chat {
  private root = $("chat");
  private messages = h("div.messages");
  private input = h("textarea", { placeholder: "Ask about this building…" }) as HTMLTextAreaElement;
  private demoSelect = h("select") as HTMLSelectElement;
  private sendBtn = h("button.primary", {}, "Ask");
  private model: Manifest | null = null;
  private history: Answer[] = [];
  private questions: DemoQuestion[] = [];
  private mode: Mode = "hybrid";
  private busy = false;
  replayOn = localStorage.getItem("replayOn") === "1";

  constructor(private viewer: Viewer) {
    this.sendBtn.addEventListener("click", () => this.send());
    this.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); this.send(); }
    });
    this.demoSelect.addEventListener("change", () => {
      if (this.demoSelect.value) this.input.value = this.demoSelect.value;
      this.demoSelect.selectedIndex = 0;
      this.input.focus();
    });
    this.render();
  }

  async setModel(m: Manifest | null) {
    this.model = m;
    this.history = m ? this.kept.get(m.workspace_id) ?? [] : [];
    this.questions = [];
    this.render();
    if (m) {
      try {
        this.questions = await cached(`questions:v4:${m.workspace_id}`, () => api.questions(m.workspace_id));
      } catch { this.questions = []; }
      this.renderInput();
    }
  }

  // chat history lives only while the page is open, so each visit starts with an empty chat
  private kept = new Map<string, typeof this.history>();

  private persist() {
    if (this.model) this.kept.set(this.model.workspace_id, this.history.slice(-50));
  }

  render() {
    const m = this.model;
    const replayToggle = h("input", { type: "checkbox", checked: this.replayOn,
      onchange: (e: Event) => {
        this.replayOn = (e.target as HTMLInputElement).checked;
        localStorage.setItem("replayOn", this.replayOn ? "1" : "0");
        this.render();
      } });
    const loadInput = h("input", { type: "file", accept: ".json", class: "hidden",
      onchange: async () => {
        const f = loadInput.files?.[0];
        if (!f) return;
        try {
          const s = await replay.load(f);
          alert(`Loaded ${s.items.length} saved answers for ${s.model_name}`);
          this.renderInput();
        } catch (err) { alert(String(err)); }
      } }) as HTMLInputElement;
    clear(this.root,
      h("div.chat-head", {},
        h("label.replay", { class: this.replayOn ? "on" : "", title: "Answer from the saved session, no API calls" },
          replayToggle, "Replay"),
        h("div", {},
          h("button.ghost", { title: "Load a saved session file", onclick: () => loadInput.click() }, "Load"),
          h("button.ghost", { title: "Save this chat for replay", disabled: !m || !this.history.some((a) => !a.replayed && !a.error),
            onclick: () => this.save() }, "Save session"),
          h("button.ghost", { title: "Clear this chat", disabled: !this.history.length,
            onclick: () => { this.history = []; this.persist(); this.viewer.clear(); this.render(); } }, "Clear"),
          loadInput)),
      this.messages,
      h("div.chat-input", {}));
    this.renderMessages();
    this.renderInput();
  }

  private renderInput() {
    const box = this.root.querySelector(".chat-input") as HTMLElement;
    const m = this.model;
    const saved = m ? replay.get(m.workspace_id)?.items ?? [] : [];
    const list = this.replayOn
      ? saved.map((a) => ({ kind: a.mode, question: a.question, expected: "" }))
      : this.questions.map((q) => ({ kind: q.kind, question: q.question, expected: q.expected }));
    clear(this.demoSelect, h("option", { value: "" }, this.replayOn ? `Saved questions (${list.length})` : "Demo questions"),
      ...list.map((q) => h("option", { value: q.question, title: q.expected ? `Expected: ${q.expected}` : "" },
        `${q.kind}: ${q.question}`)));
    const modes = h("div.modes", {}, ...MODES.map(([k, label]) =>
      h("button", { class: k === this.mode ? "on" : "", disabled: k === "vector" && m !== null && !m.vector_ready && !this.replayOn,
        title: k === "vector" && m && !m.vector_ready ? "Not embedded yet" : "",
        onclick: () => { this.mode = k; this.renderInput(); } }, label)));
    const ready = !!m && (this.replayOn || m.status !== "ingesting");
    this.input.disabled = !ready || this.busy;
    this.sendBtn.toggleAttribute("disabled", !ready || this.busy);
    this.demoSelect.disabled = !m;
    clear(box, h("div.row", {}, modes, this.demoSelect), h("div.row", {}, this.input, this.sendBtn));
  }

  private renderMessages() {
    if (!this.model) {
      clear(this.messages, h("div.empty-chat", {}, "Select a model to start."));
      return;
    }
    if (!this.history.length) {
      clear(this.messages, h("div.empty-chat", {}, "Ask a question, or pick one from Demo questions."));
      return;
    }
    clear(this.messages, ...this.history.flatMap((a) => [h("div.msg-q", {}, a.question), this.answerView(a)]));
    this.messages.scrollTop = this.messages.scrollHeight;
  }

  private answerView(a: Answer): HTMLElement {
    const ids = a.evidence.map((e) => e.global_id);
    const chips = a.evidence.slice(0, MAX_CHIPS).map((e) => {
      const chip = h("button.chip", { title: `${e.name}\n${e.ifc_type} · ${e.storey ?? "no storey"}\n${e.global_id}\n${e.why}`,
        onclick: () => {
          this.messages.querySelectorAll(".chip.focus").forEach((c) => c.classList.remove("focus"));
          chip.classList.add("focus");
          this.viewer.focus(e.global_id);
        } }, shortName(e.name), " ", h("small", {}, `${e.ifc_type.replace(/^Ifc/, "")} · ${e.storey ?? "–"}`));
      return chip;
    });
    const more = a.evidence.length > MAX_CHIPS ? h("span.more", {}, `+${a.evidence.length - MAX_CHIPS} more`) : null;
    const showAll = ids.length ? h("button.ghost", { onclick: () => this.viewer.highlight(ids) },
      `Show all ${ids.length} in model`) : null;
    const how = h("details.how", {}, h("summary", {}, "How I got this"),
      h("div.kv", {},
        h("span", {}, "route ", h("b", {}, a.mode === "router" ? `router → ${a.route}` : a.route)),
        h("span", {}, "latency ", h("b", {}, `${(a.latency_ms / 1000).toFixed(1)} s`)),
        h("span", {}, "tokens ", h("b", {}, a.tokens.toLocaleString())),
        a.repair_attempts > 0 && h("span", {}, "Cypher repairs ", h("b", {}, a.repair_attempts)),
        h("span", {}, "model ", h("b", {}, a.model)),
        a.replayed && h("span", {}, h("b", {}, "replayed"))),
      a.cypher && h("div", {}, h("div", {}, "Generated Cypher"), h("pre", {}, a.cypher)),
      a.retrieved_chunks.length > 0 && h("div", {},
        h("div", {}, `Retrieved chunks (${a.retrieved_chunk_ids.length}, first ${a.retrieved_chunks.length} shown)`),
        ...a.retrieved_chunks.map((c) => h("div.chunk", {}, h("b", {}, c.id), " ", c.text))));
    if (a.error) return h("div.msg-a", {}, h("div.msg-error", {}, "Request failed"), h("div.text", {}, a.error));
    return h("div.msg-a", { class: a.declined ? "declined" : "" },
      a.declined && h("div.badge-declined", {}, "No answer in the data"),
      h("div.text", {}, a.answer),
      a.declined && a.decline_reason && h("div.reason", {}, a.decline_reason),
      chips.length > 0 && h("div.chips", {}, ...chips, more, showAll),
      how);
  }

  private async send() {
    const q = this.input.value.trim();
    const m = this.model;
    if (!q || !m || this.busy) return;
    this.busy = true;
    this.input.value = "";
    this.renderInput();
    if (!this.history.length) clear(this.messages);
    this.messages.append(h("div.msg-q", {}, q),
      h("div.msg-a", {}, h("div.skeleton.sk-line", { style: "width:90%" }), h("div.skeleton.sk-line", { style: "width:60%" })));
    this.messages.scrollTop = this.messages.scrollHeight;
    let answer: Answer;
    try {
      if (this.replayOn) {
        const saved = replay.find(m.workspace_id, q, this.mode);
        if (!saved) throw new Error("This question is not in the saved session.");
        await new Promise((r) => setTimeout(r, 400));
        answer = { ...saved, replayed: true };
      } else {
        answer = await api.chat(m.workspace_id, q, this.mode);
      }
    } catch (err) {
      answer = errorAnswer(q, this.mode, String((err as Error).message));
    }
    this.history.push(answer);
    this.persist();
    this.busy = false;
    this.render();
    if (answer.declined || !answer.evidence.length) {
      await this.viewer.clear();
      await this.viewer.fit();
    }
    else await this.viewer.highlight(answer.evidence.map((e) => e.global_id));
  }

  private async save() {
    if (!this.model) return;
    const s = await replay.save(this.model.workspace_id, this.model.name, this.history);
    alert(`Saved ${s.items.length} answers for replay.`);
    this.render();
  }
}

function shortName(name: string): string {
  const parts = name.split(":");
  const s = parts.length > 2 ? `${parts[0]}:${parts[parts.length - 1]}` : name;
  return s.length > 34 ? `${s.slice(0, 32)}…` : s;
}

function errorAnswer(question: string, mode: Mode, message: string): Answer {
  return { question, mode, answer: "", error: message, declined: false, decline_reason: null,
    evidence: [], route: mode, cypher: null, retrieved_chunk_ids: [], retrieved_chunks: [], repair_attempts: 0,
    latency_ms: 0, tokens: 0, model: "", replayed: false };
}
