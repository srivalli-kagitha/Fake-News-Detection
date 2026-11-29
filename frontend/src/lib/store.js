import { useEffect, useState } from "react";

// State that survives switching between pages (cleared on a refresh, which starts a clean page).
// Values live in this module, not in the page, so a check that is still running when you open
// another page still lands here, and the result is waiting when you come back.
const memory = new Map();
const listeners = new Map();

// Older versions kept results in sessionStorage across refreshes: remove those leftovers.
try {
  Object.keys(sessionStorage)
    .filter((k) => k.startsWith("truthlens:"))
    .forEach((k) => sessionStorage.removeItem(k));
} catch {
  // storage blocked: nothing to clean
}

export function setKept(key, value) {
  const next = typeof value === "function" ? value(memory.get(key)) : value;
  memory.set(key, next);
  listeners.get(key)?.forEach((fn) => fn(next));
}

// Run tokens: each new check on a page (or a report opened from History) gets a new number, and a
// check that finishes after that only writes its result if its number is still the current one.
const runs = new Map();
export function startRun(page) {
  const id = (runs.get(page) || 0) + 1;
  runs.set(page, id);
  return id;
}
export const isCurrentRun = (page, id) => runs.get(page) === id;

// A check handed over from the Start page runs once per navigation, even when React (StrictMode in
// development) mounts the page twice.
const arrivals = new Set();
export function firstArrival(locationKey) {
  if (arrivals.has(locationKey)) return false;
  arrivals.add(locationKey);
  return true;
}

// Like useState, but kept across page switches as described above.
export function useKept(key, initial) {
  const [value, setValue] = useState(() => (memory.has(key) ? memory.get(key) : initial));
  useEffect(() => {
    if (!listeners.has(key)) listeners.set(key, new Set());
    const set = listeners.get(key);
    set.add(setValue);
    if (memory.has(key)) setValue(memory.get(key)); // changed while this page was closed
    return () => set.delete(setValue);
  }, [key]);
  return [value, (v) => setKept(key, v)];
}
