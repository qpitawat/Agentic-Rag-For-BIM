import { api, type Answer } from "./api";

// a saved demo session: the answers of one model, played back without any API call
export interface Session { model_id: string; model_name: string; saved_at: string; items: Answer[] }

const key = (id: string) => `replay:${id}`;
const norm = (q: string) => q.trim().toLowerCase().replace(/\s+/g, " ");

export const replay = {
  get(id: string): Session | null {
    const raw = localStorage.getItem(key(id));
    return raw ? (JSON.parse(raw) as Session) : null;
  },

  // keep it in the browser, on the backend (if it is up) and as a downloaded file
  async save(id: string, name: string, history: Answer[]): Promise<Session> {
    const fresh = history.filter((a) => !a.replayed && !a.error);
    const old = (replay.get(id)?.items ?? []).filter((a) => !fresh.some((b) => norm(b.question) === norm(a.question) && b.mode === a.mode));
    const items = [...old, ...fresh];
    const session = { model_id: id, model_name: name, saved_at: new Date().toISOString(), items };
    localStorage.setItem(key(id), JSON.stringify(session));
    api.saveReplay(id, session).catch(() => undefined);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(session, null, 1)], { type: "application/json" }));
    link.download = `replay_${id}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
    return session;
  },

  async load(file: File): Promise<Session> {
    const session = JSON.parse(await file.text()) as Session;
    if (!session.model_id || !Array.isArray(session.items)) throw new Error("not a replay file");
    localStorage.setItem(key(session.model_id), JSON.stringify(session));
    return session;
  },

  find(id: string, question: string, mode: string): Answer | null {
    const items = replay.get(id)?.items ?? [];
    const same = items.filter((a) => norm(a.question) === norm(question));
    return same.find((a) => a.mode === mode) ?? same[0] ?? null;
  },
};
