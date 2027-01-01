// Saves waiting to reach Google Drive, one slot per file. A save that fails stays here until it works, so a lost
// sign-in or connection never drops a change. Saves of one file never overlap, and only the newest is kept.
export function saveQueue(onChange = () => {}) {
  const jobs = new Map(); // file key -> { save: waiting to run, running: promise, error: why the last try failed }
  async function go(key, job) {
    while (job.save) {
      const save = job.save;
      job.save = null;
      try { await save(); job.error = null; } catch (e) { job.save ??= save; job.error = e; break; }
    }
    job.running = null;
    if (!job.save) jobs.delete(key);
    onChange();
  }
  const run = (key, job) => (job.running ??= go(key, job));
  return {
    // save() is called when it is this file's turn, so it should read the data then, not before.
    put(key, save) {
      if (!jobs.has(key)) jobs.set(key, { save: null, running: null, error: null });
      const job = jobs.get(key);
      job.save = save;
      return run(key, job);
    },
    drop(key) { const job = jobs.get(key); if (job) { job.save = null; if (!job.running) jobs.delete(key); } onChange(); },
    retry: () => Promise.all([...jobs].map(([key, job]) => run(key, job))),
    get size() { return jobs.size; },
    get error() { return [...jobs.values()].find((j) => j.error)?.error ?? null; },
  };
}
