export type Status = "ingesting" | "awaiting_confirmation" | "embedding" | "ready" | "failed";

export interface Storey { global_id: string; name: string; elevation: number | null }

export interface Estimate {
  chunks: number; est_tokens: number; embedding_calls: number; embedding_model: string;
  allowed: boolean; max_chunks: number;
}

export interface Manifest {
  workspace_id: string; filename: string; name: string; elements: number; storeys: Storey[];
  status: Status; step: string; vector_ready: boolean; error: string | null; estimate: Estimate;
  size_mb: number; created: string;
}

export interface Element {
  global_id: string; name: string; ifc_type: string; tag: string; storey: string | null;
  psets: Record<string, Record<string, string>>;
}

export interface Evidence { global_id: string; name: string; ifc_type: string; storey: string | null; why: string }

export type Mode = "hybrid" | "graph" | "vector" | "router";

export interface Answer {
  question: string; mode: Mode; answer: string; declined: boolean; decline_reason: string | null;
  evidence: Evidence[]; route: string; cypher: string | null; retrieved_chunk_ids: string[];
  retrieved_chunks: { id: string; text: string }[]; repair_attempts: number;
  latency_ms: number; tokens: number; model: string; replayed?: boolean; error?: string;
}

export interface DemoQuestion { kind: string; question: string; expected: string; expected_ids: string[] }

export interface ProgressEvent {
  step: string; state: string; message: string; manifest?: Manifest; estimate?: Estimate;
  done?: number; total?: number;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not json */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export const api = {
  health: () => call<{ ok: boolean; llm_model: string | null }>("/api/health"),
  models: () => call<Manifest[]>("/api/models"),
  model: (id: string) => call<Manifest>(`/api/models/${id}`),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return call<Manifest>("/api/models", { method: "POST", body: form });
  },
  embed: (id: string) => call<Manifest>(`/api/models/${id}/embed`, { method: "POST" }),
  remove: (id: string) => call<unknown>(`/api/models/${id}`, { method: "DELETE" }),
  elements: (id: string) => call<Record<string, Element>>(`/api/models/${id}/elements`),
  questions: (id: string) => call<DemoQuestion[]>(`/api/models/${id}/questions`),
  chat: (id: string, question: string, mode: Mode) => call<Answer>(`/api/models/${id}/chat`, json({ question, mode })),
  ifc: async (id: string) => {
    const res = await fetch(`/api/models/${id}/ifc`);
    if (!res.ok) throw new Error(`IFC download failed (${res.status})`);
    return new Uint8Array(await res.arrayBuffer());
  },
  saveReplay: (name: string, data: unknown) =>
    call(`/api/replays/${name}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) }),
  progress: (id: string, onEvent: (e: ProgressEvent) => void) => {
    const es = new EventSource(`/api/models/${id}/progress`);
    es.onmessage = (m) => onEvent(JSON.parse(m.data));
    return () => es.close();
  },
};
