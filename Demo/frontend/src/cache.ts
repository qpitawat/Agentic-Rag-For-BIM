// IndexedDB store, one record per key
const DB = "bim-rag-demo";
const STORE = "cache";

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function tx<T>(mode: IDBTransactionMode, run: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  return new Promise((resolve, reject) => {
    const req = run(db.transaction(STORE, mode).objectStore(STORE));
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export const cache = {
  get: <T>(key: string) => tx<T | undefined>("readonly", (s) => s.get(key) as IDBRequest<T | undefined>),
  set: (key: string, value: unknown) => tx("readwrite", (s) => s.put(value, key)),
  remove: (key: string) => tx("readwrite", (s) => s.delete(key)),
  // the fragments of a model are tied to the converter version
  fragKey: (id: string) => `frag:3.6:${id}`,
};

// fetch from the API and keep a copy; fall back to the copy when the API is down
export async function cached<T>(key: string, load: () => Promise<T>): Promise<T> {
  try {
    const value = await load();
    cache.set(key, value).catch(() => undefined);
    return value;
  } catch (e) {
    const old = await cache.get<T>(key);
    if (old !== undefined) return old;
    throw e;
  }
}
