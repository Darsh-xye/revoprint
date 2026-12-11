// RevoPrint web page.
// The user's key lives in this browser (localStorage), standing in for a phone keystore.
// All user-visible text is set with textContent; nothing from the server becomes HTML.
"use strict";

const $ = (id) => document.getElementById(id);
const UID_RE = /^[A-Za-z0-9_.-]{1,64}$/;
const keyName = (uid) => `revoprint.key.${uid}`;
let THRESHOLD = 0.668;

// ---------------------------------------------------------------- small helpers
function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k === "style") n.style.cssText = v;   // CSSOM, allowed under the page's CSP
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid != null) n.append(kid instanceof Node ? kid : document.createTextNode(kid));
  return n;
}

function status(kind, label) {
  const icon = { good: "✓", bad: "✕", neutral: "•" }[kind];
  return el("div", { class: `status ${kind}` }, el("span", { class: "ico", "aria-hidden": "true", text: icon }), label);
}

function randomToken() {
  const b = new Uint8Array(8);
  crypto.getRandomValues(b);
  return [...b].map((x) => x.toString(16).padStart(2, "0")).join("");
}

const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

async function api(path, { form, json, method } = {}) {
  const headers = {};
  const k = $("apikey").value.trim();
  if (k) headers["X-API-Key"] = k;
  let body;
  if (form) body = form;
  if (json) { body = JSON.stringify(json); headers["Content-Type"] = "application/json"; }
  const res = await fetch(path, { method: method || (body ? "POST" : "GET"), body, headers });
  let data = null;
  try { data = await res.json(); } catch { /* not json */ }
  if (!res.ok) {
    const d = data?.detail;
    const msg = typeof d === "string" ? d : d?.error || (Array.isArray(d) ? d[0]?.msg : null);
    const err = new Error(msg || `Request failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

function needKey(id) {
  const k = $(id).value.trim();
  if (!k) throw new Error("Enter your key (the 16 characters you got when you enrolled).");
  return k;
}

function formOf(fields) {
  const f = new FormData();
  for (const [k, v] of Object.entries(fields)) f.append(k, v);
  return f;
}

async function busy(btn, fn, onError) {
  btn.disabled = true;
  btn.classList.add("busy");
  try { await fn(); }
  catch (e) { (onError || showError)(e); }
  finally { btn.disabled = false; btn.classList.remove("busy"); pollFeed(); }
}

// ---------------------------------------------------------------- tooltip
const tip = () => $("tip");
function attachTip(node, textFn) {
  node.addEventListener("mousemove", (e) => {
    const t = tip();
    t.textContent = textFn(e);
    t.hidden = false;
    const x = Math.min(e.clientX + 12, window.innerWidth - t.offsetWidth - 8);
    t.style.left = `${x}px`;
    t.style.top = `${e.clientY + 14}px`;
  });
  node.addEventListener("mouseleave", () => { tip().hidden = true; });
}

// ---------------------------------------------------------------- fingerprint slots
const SAMPLE_NAMES = { 1: "Sample print, scan 1", 2: "Sample print, scan 2" };
const sampleCache = {};
async function sampleFile(n) {
  if (!sampleCache[n]) {
    const blob = await (await fetch(`/static/samples/finger_${n}.png`)).blob();
    sampleCache[n] = new File([blob], `sample_${n}.png`, { type: "image/png" });
  }
  return sampleCache[n];
}

class Slot {
  constructor(root) {
    this.root = root;
    this.file = null;
    this.scan = el("div", { class: "scan" }, el("span", { class: "empty", text: "drop an image" }));
    this.input = el("input", { type: "file", accept: "image/png,image/jpeg,image/bmp" });
    this.name = el("div", { class: "slot-name", text: "No image yet" });
    const pick = el("button", { class: "btn small", type: "button", text: "Upload…", onclick: () => this.input.click() });
    const s1 = el("button", { class: "btn small", type: "button", text: "Sample 1", onclick: () => this.useSample(1) });
    const s2 = el("button", { class: "btn small", type: "button", text: "Sample 2", onclick: () => this.useSample(2) });
    root.append(this.scan, el("div", { class: "slot-ctl" }, this.name, el("div", { class: "row" }, s1, s2, pick)), this.input);
    this.input.addEventListener("change", () => this.input.files[0] && this.set(this.input.files[0], this.input.files[0].name));
    root.addEventListener("dragover", (e) => { e.preventDefault(); root.classList.add("drag"); });
    root.addEventListener("dragleave", () => root.classList.remove("drag"));
    root.addEventListener("drop", (e) => {
      e.preventDefault();
      root.classList.remove("drag");
      const f = e.dataTransfer.files[0];
      if (f) this.set(f, f.name);
    });
    if (root.dataset.default) this.useSample(Number(root.dataset.default));
  }
  async useSample(n) { this.set(await sampleFile(n), SAMPLE_NAMES[n]); }
  set(file, label) {
    this.file = file;
    const img = el("img", { alt: label });
    img.src = URL.createObjectURL(file);
    img.onload = () => URL.revokeObjectURL(img.src);
    this.scan.replaceChildren(img);
    this.name.textContent = label;
  }
  need() {
    if (!this.file) throw new Error("Choose a fingerprint image first.");
    return this.file;
  }
  scanning(on) { this.scan.classList.toggle("scanning", on); }
}
const slots = {};

// ---------------------------------------------------------------- visuals
// Score meter. Domain -0.4..1; bar anchored at 0; threshold tick labelled.
function meter(score, { goodWhenMatch = true, caption } = {}) {
  const lo = -0.4, hi = 1.0;
  const pos = (v) => `${((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * 100}%`;
  const match = score >= THRESHOLD;
  const good = match === goodWhenMatch;
  const fill = el("div", { class: "meter-fill" });
  fill.style.background = good ? "var(--good)" : "var(--bad)";
  fill.style.left = pos(0);
  fill.style.width = "0%";
  const track = el("div", { class: "meter-track" },
    fill,
    el("div", { class: "meter-zero", style: `left:${pos(0)}` }, el("span", { text: "0" })),
    el("div", { class: "meter-thr", style: `left:${pos(THRESHOLD)}` }, el("span", { text: `threshold ${THRESHOLD.toFixed(3)}` })));
  attachTip(track, () => `score ${score.toFixed(4)} · needs ${THRESHOLD.toFixed(4)}`);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const a = (Math.min(0, Math.max(lo, score)) - lo) / (hi - lo) * 100;
    const b = (Math.max(0, Math.min(hi, score)) - lo) / (hi - lo) * 100;
    fill.style.left = `${a}%`;
    fill.style.width = `${b - a}%`;
  }));
  return el("div", { class: "meter", role: "img", "aria-label": `Score ${score.toFixed(3)}, threshold ${THRESHOLD.toFixed(3)}, ${match ? "match" : "no match"}` },
    el("div", { class: "meter-top" },
      status(good ? "good" : "bad", caption || (match ? "Match" : "No match")),
      el("span", { class: "meter-val", text: score.toFixed(3) })),
    track);
}

// Diverging colour for a template value: blue (neg) - grey (0) - red (pos), capped at ±0.15.
const NEG = [0x33, 0x8c, 0xed], MID = [0x38, 0x38, 0x38], POS = [0xeb, 0x62, 0x63];
function divColor(v) {
  const t = Math.max(-1, Math.min(1, v / 0.15));
  const end = t < 0 ? NEG : POS, a = Math.abs(t);
  const c = MID.map((m, i) => Math.round(m + (end[i] - m) * a));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function heatmap(template, label) {
  const g = el("div", { class: "grid", role: "img", "aria-label": `${label}: ${template.length} numbers shown as a 16 by 16 grid` });
  template.slice(0, 256).forEach((v) => {
    const c = el("i");
    c.style.background = divColor(v);
    g.append(c);
  });
  attachTip(g, (e) => {
    const i = [...g.children].indexOf(e.target);
    return i >= 0 ? `${label} · #${i}: ${template[i] >= 0 ? "+" : ""}${template[i].toFixed(4)}` : label;
  });
  return g;
}

const legend = () => el("div", { class: "legend" }, el("span", { text: "−0.15" }), el("span", { class: "legend-bar" }), el("span", { text: "+0.15" }));

// ---------------------------------------------------------------- Try it
function uid() {
  const v = $("uid").value.trim();
  if (!UID_RE.test(v)) throw new Error("User ID: letters, digits, '.', '_' or '-' only.");
  return v;
}
function storedKey(u) { try { return localStorage.getItem(keyName(u)); } catch { return null; } }
function refreshKeyStatus() {
  const v = $("uid").value.trim();
  const k = UID_RE.test(v) ? storedKey(v) : null;
  $("key-status").textContent = !v ? "" : k ? "🔑 This browser holds a key for this user." : "No key for this user in this browser.";
  if (k) { $("verify-key").value = k; $("acct-key").value = k; }
}

function showResult(...nodes) {
  const box = $("result");
  box.hidden = false;
  box.replaceChildren(...nodes);
  box.style.animation = "none"; void box.offsetWidth; box.style.animation = "";
}
function showError(e) { showResult(status("bad", e.message)); }

function selectTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll(".tab").forEach((s) => { s.hidden = s.id !== `tab-${name}`; });
  $("result").hidden = true;
}

function downloadKey(u, token) {
  const blob = new Blob([`RevoPrint key for ${u}\n${token}\n\nKeep this private. The server does not have a copy.\n`], { type: "text/plain" });
  const a = el("a", { download: `revoprint-key-${u}.txt` });
  a.href = URL.createObjectURL(blob);
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function setupTry() {
  $("uid").addEventListener("input", refreshKeyStatus);
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => selectTab(b.dataset.tab)));

  $("enroll-btn").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const u = uid();
    if (!$("consent").checked) throw new Error("Tick the consent box to enroll.");
    const slot = slots.enroll;
    slot.scanning(true);
    try {
      const r = await api(`/v1/users/${encodeURIComponent(u)}/enroll`, { form: formOf({ image: slot.need(), consent: "true" }) });
      const remember = $("remember").checked;
      if (remember) { try { localStorage.setItem(keyName(u), r.key_token); } catch { /* private mode */ } }
      refreshKeyStatus();
      showResult(
        status("good", `Enrolled “${u}” · key version ${r.key_version}`),
        el("div", { class: "token", text: r.key_token }),
        el("div", { class: "row" },
          el("button", { class: "btn small", text: "Copy", onclick: () => navigator.clipboard?.writeText(r.key_token) }),
          el("button", { class: "btn small", text: "Download key file", onclick: () => downloadKey(u, r.key_token) })),
        el("p", { class: "hint", text: "This is your key. The server does not keep it. " +
          (remember ? "This browser saved it; keep a copy somewhere safe too." : "Save it now: you'll need it to sign in.") }));
    } finally { slot.scanning(false); }
  }));

  $("verify-btn").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const u = uid();
    const slot = slots.verify;
    slot.scanning(true);
    try {
      const r = await api(`/v1/users/${encodeURIComponent(u)}/verify`,
        { form: formOf({ image: slot.need(), key_token: needKey("verify-key") }) });
      showResult(meter(r.score, { caption: r.match ? `Signed in as “${u}”` : "Not a match" }));
    } finally { slot.scanning(false); }
  }));

  const acct = (action) => (e) => busy(e.currentTarget, async () => {
    const u = uid();
    if (action === "delete" && !confirm(`Delete “${u}” and everything stored about them?`)) return;
    const slot = slots.account;
    slot.scanning(true);
    try {
      await api(`/v1/users/${encodeURIComponent(u)}/${action}`,
        { form: formOf({ image: slot.need(), key_token: needKey("acct-key") }) });
    } finally { slot.scanning(false); }
    try { localStorage.removeItem(keyName(u)); } catch { /* ignore */ }
    $("verify-key").value = ""; $("acct-key").value = "";
    refreshKeyStatus();
    showResult(status("good", action === "revoke" ? "Key revoked" : "Account deleted"),
      el("p", { class: "hint", text: action === "revoke" ? "Your old template is gone. Enroll again to get a new key."
        : "Nothing about this user is stored any more." }));
  });
  $("revoke-btn").addEventListener("click", acct("revoke"));
  $("delete-btn").addEventListener("click", acct("delete"));
}

// ---------------------------------------------------------------- Breach Lab
const lab = { id: null, bank: null, gym: null, stolen: null, newBank: null, results: {} };

function setStep(n, state) { $(`step-${n}`).dataset.state = state; }
function unlock(n, ids) {
  setStep(n, "active");
  ids.forEach((id) => { $(id).disabled = false; });
}
function labError(outId) { return (e) => $(outId).replaceChildren(status("bad", e.message)); }

function keyChip(token) { return el("span", { class: "chip", title: "kept on Alice's phone" }, "🔑 ", `${token.slice(0, 4)}…${token.slice(-4)}`); }

function labReset() {
  Object.assign(lab, { id: null, bank: null, gym: null, stolen: null, newBank: null, results: {} });
  for (const id of ["out-1", "out-2", "out-link", "out-photo", "out-replay", "out-4", "out-5"]) $(id).replaceChildren();
  for (const id of ["lab-steal", "atk-link", "atk-photo", "atk-replay", "lab-revoke", "lab-again", "lab-alice"]) $(id).disabled = true;
  $("lab-enroll").disabled = false;
  setStep(1, "active"); [2, 3, 4, 5].forEach((n) => setStep(n, "locked"));
  $("lab-id").textContent = "";
}

async function labEnrollAt(service, file) {
  const fields = { image: file, service };
  if (lab.id) fields.lab_id = lab.id;
  const r = await api("/v1/demo/lab/enroll", { form: formOf(fields) });
  lab.id = r.lab_id;
  $("lab-id").textContent = `Sandbox ${r.lab_id} · deleted automatically after 2 hours`;
  return r;
}

function setupLab() {
  $("lab-reset").addEventListener("click", labReset);

  $("lab-enroll").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const slot = slots.lab;
    const file = slot.need();
    slot.scanning(true);
    try {
      lab.bank = await labEnrollAt("bank", file);
      lab.gym = await labEnrollAt("gym", file);
    } finally { slot.scanning(false); }
    $("out-1").replaceChildren(
      el("div", { class: "pair" },
        el("div", {}, el("h4", {}, "Bank's database", keyChip(lab.bank.key_token)), heatmap(lab.bank.template, "Bank template")),
        el("div", {}, el("h4", {}, "Gym's database", keyChip(lab.gym.key_token)), heatmap(lab.gym.template, "Gym template"))),
      legend(),
      el("p", { class: "hint", text: "Same finger, two keys, two unrelated-looking templates. Hover a cell to see its value." }));
    $("lab-enroll").disabled = true;
    setStep(1, "done");
    unlock(2, ["lab-steal"]);
  }, labError("out-1")));

  $("lab-steal").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const d = await api(`/v1/demo/lab/${lab.id}/dump`);
    lab.stolen = Object.fromEntries(d.rows.map((r) => [r.service, r]));
    const rows = d.rows.map((r) => el("tr", {},
      el("td", { text: r.user_id }), el("td", { text: r.status }), el("td", { text: String(r.key_version) }),
      el("td", { text: `[${r.template.slice(0, 3).map((v) => v.toFixed(3)).join(", ")}, … ${r.template.length} numbers]` })));
    $("out-2").replaceChildren(
      el("div", { class: "term" },
        el("div", {}, el("span", { class: "p", text: "attacker$ " }), "sqlite3 stolen.db 'SELECT * FROM users'"),
        el("table", {}, el("tr", {}, ...["user_id", "status", "key_version", "template"].map((h) => el("th", { text: h }))), rows),
        el("div", { class: "c", text: "-- looking for keys…" }),
        el("div", {}, "keys found: ", el("span", { class: "none", text: String(d.keys_found) }), el("span", { class: "c", text: "   (there is no key column)" }))),
      el("p", { class: "hint", text: "No fingerprint images, no raw embeddings, no keys. Just protected templates." }));
    $("lab-steal").disabled = true;
    setStep(2, "done");
    unlock(3, ["atk-link", "atk-photo", "atk-replay"]);
  }, labError("out-2")));

  // Attack A: link across services
  $("atk-link").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const protectedSim = dot(lab.stolen.bank.template, lab.stolen.gym.template);
    const raw = await api("/v1/demo/raw-compare", { form: formOf({ image_a: await sampleFile(1), image_b: await sampleFile(2) }) });
    lab.results.link = protectedSim >= THRESHOLD;
    $("out-link").replaceChildren(
      status(lab.results.link ? "bad" : "good", lab.results.link ? "Linked" : "Can't link them"),
      el("div", { class: "stats2" },
        el("div", { class: "stat" }, el("span", { class: "stat-v", text: protectedSim.toFixed(3) }), el("span", { class: "stat-k", text: "RevoPrint: Bank vs Gym" })),
        el("div", { class: "stat" }, el("span", { class: "stat-v", text: raw.score.toFixed(3) }), el("span", { class: "stat-k", text: "Unprotected system: same finger" }))),
      el("p", { class: "hint", text: `Without protection the two rows would score ${raw.score.toFixed(2)} and give Alice away. With different keys they look like strangers.` }));
    checkAttacksDone();
  }, labError("out-link")));

  // Attack B: photo of finger + guessed key
  $("atk-photo").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const r = await api(`/v1/users/${lab.bank.user_id}/verify`, { form: formOf({ image: await sampleFile(2), key_token: randomToken() }) });
    lab.results.photo = r.match;
    $("out-photo").replaceChildren(meter(r.score, { goodWhenMatch: false, caption: r.match ? "Attacker got in" : "Blocked" }),
      el("p", { class: "hint", text: "Right finger, wrong key: the protector maps it somewhere unrelated." }));
    checkAttacksDone();
  }, labError("out-photo")));

  // Attack C: replay the stolen template
  $("atk-replay").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const r = await api(`/v1/demo/lab/${lab.id}/replay`, { json: { service: "bank", template: lab.stolen.bank.template } });
    lab.results.replay = r.match;
    $("out-replay").replaceChildren(meter(r.score, { goodWhenMatch: false, caption: r.match ? "Attacker got in" : "Blocked" }),
      el("p", { class: "hint", text: r.match ? "This one works: a stolen template matches itself. That's exactly why it has to be revocable."
        : "Blocked." }));
    checkAttacksDone();
  }, labError("out-replay")));

  $("lab-revoke").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    await api(`/v1/demo/lab/${lab.id}/revoke`, { json: { service: "bank" } });
    lab.newBank = await labEnrollAt("bank", slots.lab.need());
    const sim = dot(lab.stolen.bank.template, lab.newBank.template);
    $("out-4").replaceChildren(
      el("div", { class: "pair" },
        el("div", {}, el("h4", {}, "Stolen (old key)", el("span", { class: "chip", text: "v1 · revoked" })), heatmap(lab.stolen.bank.template, "Stolen template")),
        el("div", {}, el("h4", {}, "New (new key)", keyChip(lab.newBank.key_token)), heatmap(lab.newBank.template, "New template"))),
      legend(),
      el("div", { class: "stats2" },
        el("div", { class: "stat" }, el("span", { class: "stat-v", text: sim.toFixed(3) }), el("span", { class: "stat-k", text: "similarity, stolen vs new" })),
        el("div", { class: "stat" }, el("span", { class: "stat-v", text: `v${lab.newBank.key_version}` }), el("span", { class: "stat-k", text: "key version at the Bank" }))));
    $("lab-revoke").disabled = true;
    setStep(4, "done");
    unlock(5, ["lab-again", "lab-alice"]);
  }, labError("out-4")));

  const finish = () => {
    if (lab.results.again === undefined || lab.results.alice === undefined) return;
    setStep(5, "done");
    const yes = (v) => (v ? "✕ got in" : "✓ blocked");
    const tbl = el("table", {},
      el("tr", {}, el("th", { text: "" }), el("th", { text: "before revoke" }), el("th", { text: "after revoke" })),
      el("tr", {}, el("td", { text: "replay stolen template" }), el("td", { text: yes(lab.results.replay) }), el("td", { text: yes(lab.results.again) })),
      el("tr", {}, el("td", { text: "finger photo + guessed key" }), el("td", { text: yes(lab.results.photo) }), el("td", { text: "✓ blocked" })),
      el("tr", {}, el("td", { text: "link Bank ↔ Gym" }), el("td", { text: lab.results.link ? "✕ linked" : "✓ unlinkable" }), el("td", { text: "✓ unlinkable" })),
      el("tr", {}, el("td", { text: "Alice signs in" }), el("td", { text: "—" }), el("td", { text: lab.results.alice ? "✓" : "✕" })));
    $("out-5").append(el("div", { class: "term" }, el("div", { class: "c", text: "-- scoreboard" }), tbl));
  };

  $("lab-again").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const r = await api(`/v1/demo/lab/${lab.id}/replay`, { json: { service: "bank", template: lab.stolen.bank.template } });
    lab.results.again = r.match;
    $("lab-again").disabled = true;
    $("out-5").append(el("h4", { text: "Attacker replays the stolen template" }),
      meter(r.score, { goodWhenMatch: false, caption: r.match ? "Attacker got in" : "Blocked: the stolen copy is worthless" }));
    finish();
  }, labError("out-5")));

  $("lab-alice").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const r = await api(`/v1/users/${lab.newBank.user_id}/verify`, { form: formOf({ image: await sampleFile(2), key_token: lab.newBank.key_token }) });
    lab.results.alice = r.match;
    $("lab-alice").disabled = true;
    $("out-5").append(el("h4", { text: "Alice signs in with her new key" }),
      meter(r.score, { caption: r.match ? "Welcome back, Alice" : "Rejected" }));
    finish();
  }, labError("out-5")));
}

function checkAttacksDone() {
  const r = lab.results;
  if (r.link === undefined || r.photo === undefined || r.replay === undefined) return;
  setStep(3, "done");
  unlock(4, ["lab-revoke"]);
}

// ---------------------------------------------------------------- live feed
let feedOn = false, feedTimer = null, seen = new Set(), firstFeed = true;
const KIND = {
  enroll: () => ["•", "", "enrolled"],
  verify: (a) => (a.accepted ? ["✓", "good", "signed in"] : ["✕", "bad", "rejected"]),
  replay: (a) => (a.accepted ? ["!", "warn", "replay accepted"] : ["✓", "good", "replay blocked"]),
  revoke: (a) => (a.accepted === false ? ["✕", "bad", "revoke refused"] : ["↺", "", "key revoked"]),
  delete: (a) => (a.accepted === false ? ["✕", "bad", "delete refused"] : ["–", "", "deleted"]),
  admin_revoke: () => ["↺", "", "admin revoke"],
};
function ago(ts) {
  const s = Math.max(0, Math.round(Date.now() / 1000 - ts));
  return s < 60 ? `${s}s` : s < 3600 ? `${Math.round(s / 60)}m` : `${Math.round(s / 3600)}h`;
}
async function pollFeed() {
  if (!feedOn || document.hidden) return;
  try {
    const items = await api("/v1/demo/feed");
    const list = $("feed-list");
    $("feed-empty").hidden = items.length > 0;
    list.replaceChildren(...items.map((a) => {
      const id = `${a.ts}-${a.kind}-${a.user}`;
      const [icon, cls, what] = (KIND[a.kind] || (() => ["•", "", a.kind]))(a);
      const li = el("li", { class: !firstFeed && !seen.has(id) ? "new" : "" },
        el("span", { class: `ico ${cls}`, "aria-hidden": "true", text: icon }),
        el("span", { class: "what" }, el("b", { text: a.user }), ` ${what}`, a.score != null ? ` · ${a.score.toFixed(2)}` : ""),
        el("span", { class: "when", text: ago(a.ts) }));
      seen.add(id);
      return li;
    }));
    firstFeed = false;
  } catch { /* feed is best effort */ }
}

// ---------------------------------------------------------------- how-it-works chart
function drawBars() {
  const data = [
    { name: "Unprotected", v: 0.68 },
    { name: "BioHashing", v: 1.35 },
    { name: "RevoPrint", v: 0.52, hi: true },
  ];
  const max = 1.5;
  const box = $("bars");
  box.replaceChildren(...data.map((d) => {
    const bar = el("div", { class: "bar" });
    bar.style.width = "0%";
    const val = el("span", { class: "bar-val", text: `${d.v.toFixed(2)}%` });
    const track = el("div", { class: "bar-track" }, bar, val);
    attachTip(track, () => `${d.name}: EER ${d.v.toFixed(2)}% with 50% of the print missing`);
    const io = new IntersectionObserver((ents) => {
      if (ents.some((x) => x.isIntersecting)) {
        bar.style.width = `${(d.v / max) * 100}%`;
        val.style.left = `${(d.v / max) * 100}%`;
        io.disconnect();
      }
    });
    io.observe(track);
    return el("div", { class: `bar-row${d.hi ? " hi" : ""}` }, el("span", { class: "bar-label", text: d.name }), track);
  }));
}

// ---------------------------------------------------------------- boot
document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".slot").forEach((s) => { slots[s.dataset.slot] = new Slot(s); });
  setupTry();
  setupLab();
  drawBars();
  try {
    const h = await (await fetch("/health")).json();
    THRESHOLD = h.threshold ?? THRESHOLD;
    $("apikey-box").hidden = !h.auth_required;
    if (h.demo_routes) {
      for (const n of [$("lab"), document.querySelector(".lab-link"), $("cta-lab"), $("feed")]) n.hidden = false;
      document.querySelector(".layout").classList.add("has-feed");
      feedOn = true;
      pollFeed();
      feedTimer = setInterval(pollFeed, 4000);
      document.addEventListener("visibilitychange", pollFeed);
    }
  } catch { /* server down: requests will say so */ }
});
