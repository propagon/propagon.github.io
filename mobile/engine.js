// Talks to the simulator in worker.js. One call runs at a time; cancel() stops it for good
// by ending the worker and starting a new one.
import { RUNTIME } from './config.js';

const listeners = new Set();
let worker, ready, resolveReady, rejectReady, nextId = 1;
const pending = new Map();
export const state = { phase: 'starting', text: 'Starting Python', step: 0, info: null };

function set(phase, text, step) {
  Object.assign(state, { phase, text, step: step ?? state.step });
  listeners.forEach(f => f(state));
}
export function onState(f) { listeners.add(f); f(state); return () => listeners.delete(f); }

export function start() {
  ready = new Promise((ok, no) => { resolveReady = ok; rejectReady = no; });
  ready.catch(() => {});
  set('starting', 'Starting Python', 0);
  worker = new Worker('worker.js');
  worker.onmessage = ({ data: m }) => {
    if (m.status) return set('starting', m.status, m.step);
    if (m.ready) { state.info = m.ready; set('ready', 'Ready', 4); return resolveReady(); }
    if (m.failed) { set('failed', m.failed); return rejectReady(new Error(m.failed)); }
    const p = pending.get(m.id);
    if (!p) return;
    pending.delete(m.id);
    m.ok ? p.ok(m.result) : p.no(new Error(m.error));
  };
  worker.onerror = e => { const t = e.message || 'the simulator could not start'; set('failed', t); rejectReady(new Error(t)); };
  worker.postMessage({ runtime: RUNTIME });
}

export async function call(fn, args) {
  await ready;
  return new Promise((ok, no) => {
    const id = nextId++;
    pending.set(id, { ok, no });
    worker.postMessage({ id, fn, args });
  });
}

export class Cancelled extends Error {}
export function cancel() {
  worker.terminate();
  pending.forEach(p => p.no(new Cancelled('Stopped')));
  pending.clear();
  start();
}
