// RevoPrint web page.
// The user's key lives in this browser (localStorage), standing in for a phone keystore.
// All text from the server is set with textContent; nothing is parsed as HTML.
"use strict";

const $ = (id) => document.getElementById(id);
const UID_RE = /^[A-Za-z0-9_.-]{1,64}$/;
const keyName = (uid) => `revoprint.key.${uid}`;
let THRESHOLD = 0.668;
let DEMO = false;

// ---------------------------------------------------------------- helpers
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

// Every request goes through here, so the page can show what FastAPI was asked to do.
async function api(method, path, { form, json } = {}) {
  const headers = {};
  const k = $("apikey").value.trim();
  if (k) headers["X-API-Key"] = k;
  let body;
  if (form) { body = new FormData(); for (const [f, v] of Object.entries(form)) body.append(f, v); }
  if (json) { body = JSON.stringify(json); headers["Content-Type"] = "application/json"; }
  const t0 = performance.now();
  const res = await fetch(path, { method, body, headers });
  const ms = Math.round(performance.now() - t0);
  let data = null;
  try { data = await res.json(); } catch { /* not json */ }
  const meta = { method, path, status: res.status, ms };
  if (!res.ok) {
    const d = data?.detail;
    const msg = typeof d === "string" ? d : d?.error || (Array.isArray(d) ? d[0]?.msg : null);
    const err = new Error(msg || `Request failed (${res.status})`);
    err.meta = meta;
    throw err;
  }
  return { data, meta };
}

async function busy(btn, fn, onError) {
  btn.disabled = true;
  btn.classList.add("busy");
  try { await fn(); }
  catch (e) { (onError || showError)(e); }
  finally { btn.disabled = false; btn.classList.remove("busy"); refreshDb(); }
}

function needKey(id) {
  const k = $(id).value.trim();
  if (!k) throw new Error("Enter your key (the 16 characters you got when you enrolled).");
  return k;
}

// ---------------------------------------------------------------- "behind the scenes"
// steps: [layer, text] with layer in fastapi | model | sqlite
const LAYER = { fastapi: "FastAPI", model: "Model", sqlite: "SQLite" };
function trace(meta, steps) {
  return el("details", { class: "trace", open: "" },
    el("summary", {}, "Behind the scenes"),
    el("div", { class: "req" },
      el("span", { class: "verb", text: meta.method }), " ", el("span", { text: meta.path }),
      el("span", { class: `code c${String(meta.status)[0]}`, text: String(meta.status) }),
      el("span", { class: "ms", text: `${meta.ms} ms` })),
    el("ol", {}, steps.map(([layer, text]) =>
      el("li", {}, el("span", { class: `layer ${layer}`, text: LAYER[layer] }), el("span", { class: "step-text", text })))));
}

// ---------------------------------------------------------------- tooltip
function attachTip(node, textFn) {
  const tip = $("tip");
  node.addEventListener("mousemove", (e) => {
    tip.textContent = textFn(e);
    tip.hidden = false;
    tip.style.left = `${Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
  node.addEventListener("mouseleave", () => { tip.hidden = true; });
}

// ---------------------------------------------------------------- fingerprint slots
const SAMPLE_NAMES = { 1: "Sample print, scan 1", 2: "Sample print, scan 2 (same finger)" };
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
    this.file = null;
    this.scan = el("div", { class: "scan" }, el("span", { class: "empty", text: "drop an image" }));
    this.input = el("input", { type: "file", accept: "image/png,image/jpeg,image/bmp" });
    this.name = el("div", { class: "slot-name", text: "No image yet" });
    const btn = (text, fn) => el("button", { class: "btn small", type: "button", text, onclick: fn });
    root.append(this.scan,
      el("div", { class: "slot-ctl" }, this.name,
        el("div", { class: "row" }, btn("Sample 1", () => this.useSample(1)), btn("Sample 2", () => this.useSample(2)),
          btn("Upload…", () => this.input.click()))),
      this.input);
    this.input.addEventListener("change", () => this.input.files[0] && this.set(this.input.files[0], this.input.files[0].name));
    root.addEventListener("dragover", (e) => { e.preventDefault(); root.classList.add("drag"); });
    root.addEventListener("dragleave", () => root.classList.remove("drag"));
    root.addEventListener("drop", (e) => {
      e.preventDefault();
      root.classList.remove("drag");
      if (e.dataTransfer.files[0]) this.set(e.dataTransfer.files[0], e.dataTransfer.files[0].name);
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
// Score meter: track -0.4..1, bar anchored at 0, threshold tick. Colour is backed by icon + label.
function meter(score, { goodWhenMatch = true, caption } = {}) {
  const lo = -0.4, hi = 1.0;
  const pct = (v) => ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * 100;
  const match = score >= THRESHOLD;
  const good = match === goodWhenMatch;
  const fill = el("div", { class: "meter-fill", style: `background:var(--${good ? "good" : "bad"});left:${pct(0)}%;width:0%` });
  const track = el("div", { class: "meter-track" }, fill,
    el("div", { class: "meter-zero", style: `left:${pct(0)}%` }, el("span", { text: "0" })),
    el("div", { class: "meter-thr", style: `left:${pct(THRESHOLD)}%` }, el("span", { text: `needs ${THRESHOLD.toFixed(3)}` })));
  attachTip(track, () => `score ${score.toFixed(4)} · threshold ${THRESHOLD.toFixed(4)}`);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const a = pct(Math.min(0, score)), b = pct(Math.max(0, score));
    fill.style.left = `${a}%`;
    fill.style.width = `${b - a}%`;
  }));
  return el("div", { class: "meter", role: "img", "aria-label": `Score ${score.toFixed(3)}, needs ${THRESHOLD.toFixed(3)}, ${match ? "match" : "no match"}` },
    el("div", { class: "meter-top" },
      status(good ? "good" : "bad", caption || (match ? "Match" : "No match")),
      el("span", { class: "meter-val", text: score.toFixed(3) })),
    track);
}

// Template heatmap: 256 numbers as 16x16 cells, diverging blue - grey - red, capped at ±0.15.
const NEG = [0x33, 0x8c, 0xed], MID = [0x38, 0x38, 0x38], POS = [0xeb, 0x62, 0x63];
function divColor(v) {
  const t = Math.max(-1, Math.min(1, v / 0.15));
  const end = t < 0 ? NEG : POS, a = Math.abs(t);
  const c = MID.map((m, i) => Math.round(m + (end[i] - m) * a));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
function heatmap(template, label) {
  const g = el("div", { class: "grid", role: "img", "aria-label": `${label}: 256 numbers as a 16 by 16 grid` });
  template.forEach((v) => g.append(el("i", { style: `background:${divColor(v)}` })));
  attachTip(g, (e) => {
    const i = [...g.children].indexOf(e.target);
    return i >= 0 ? `${label} · #${i}: ${template[i] >= 0 ? "+" : ""}${template[i].toFixed(4)}` : label;
  });
  return g;
}

// ---------------------------------------------------------------- 1. Try it
function uid() {
  const v = $("uid").value.trim();
  if (!UID_RE.test(v)) throw new Error("User ID: letters, digits, '.', '_' or '-' only.");
  return v;
}
function storedKey(u) { try { return localStorage.getItem(keyName(u)); } catch { return null; } }
function refreshKeyStatus() {
  const v = $("uid").value.trim();
  const k = UID_RE.test(v) ? storedKey(v) : null;
  $("key-status").textContent = !v ? "" : k ? "🔑 This browser holds a key for this user." : "No key for this user in this browser yet.";
  if (k) { $("verify-key").value = k; $("acct-key").value = k; }
}

function showResult(...nodes) {
  const box = $("result");
  box.hidden = false;
  box.replaceChildren(...nodes);
}
function showError(e) {
  showResult(status("bad", e.message),
    e.meta ? trace(e.meta, [["fastapi", `Refused the request with ${e.meta.status}: nothing was run or saved.`]]) : null);
}

function selectTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll(".tab").forEach((s) => { s.hidden = s.id !== `tab-${name}`; });
  $("result").hidden = true;
}

function setupTry() {
  $("uid").addEventListener("input", refreshKeyStatus);
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => selectTab(b.dataset.tab)));

  $("enroll-btn").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const u = uid();
    if (!$("consent").checked) throw new Error("Tick the consent box to enroll.");
    const slot = slots.enroll;
    slot.scanning(true);
    let r;
    try {
      r = await api("POST", `/v1/users/${encodeURIComponent(u)}/enroll`, { form: { image: slot.need(), consent: "true" } });
    } finally { slot.scanning(false); }
    try { localStorage.setItem(keyName(u), r.data.key_token); } catch { /* private mode */ }
    refreshKeyStatus();
    showResult(
      status("good", `Enrolled “${u}”`),
      el("div", { class: "row" }, el("span", { class: "token", text: r.data.key_token }),
        el("button", { class: "btn small", text: "Copy", onclick: () => navigator.clipboard?.writeText(r.data.key_token) })),
      el("p", { class: "hint", text: "Your key. This browser saved it; the server has no copy. Now open “Sign in”." }),
      trace(r.meta, [
        ["fastapi", "Checked the user ID, the consent and that the image looks like a fingerprint."],
        ["model", "Turned the print into 512 numbers, then mixed them with a new random key into a 256-number template."],
        ["sqlite", `INSERT INTO users (user_id, template, key_version) VALUES ('${u}', <256 numbers>, ${r.data.key_version})`],
        ["fastapi", "Sent the key back to you. It is not written anywhere on the server."],
      ]));
  }));

  $("verify-btn").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const u = uid();
    const key = needKey("verify-key");
    const slot = slots.verify;
    slot.scanning(true);
    let r;
    try {
      r = await api("POST", `/v1/users/${encodeURIComponent(u)}/verify`, { form: { image: slot.need(), key_token: key } });
    } finally { slot.scanning(false); }
    const d = r.data;
    showResult(meter(d.score, { caption: d.match ? `Signed in as “${u}”` : "Not a match" }),
      trace(r.meta, [
        ["sqlite", `SELECT template FROM users WHERE user_id = '${u}'`],
        ["model", "Made a fresh template from this print and the key you sent."],
        ["fastapi", `Compared the two: ${d.score.toFixed(3)} ${d.match ? "≥" : "<"} ${d.threshold.toFixed(3)} → ${d.match ? "match" : "no match"}.`],
        ["sqlite", `INSERT INTO attempts (user_id, kind, score, accepted) VALUES ('${u}', 'verify', ${d.score.toFixed(3)}, ${d.match ? 1 : 0})`],
      ]));
  }));

  const acct = (action) => (e) => busy(e.currentTarget, async () => {
    const u = uid();
    const key = needKey("acct-key");
    if (action === "delete" && !confirm(`Delete “${u}” and everything stored about them?`)) return;
    const slot = slots.account;
    slot.scanning(true);
    let r;
    try {
      r = await api("POST", `/v1/users/${encodeURIComponent(u)}/${action}`, { form: { image: slot.need(), key_token: key } });
    } finally { slot.scanning(false); }
    try { localStorage.removeItem(keyName(u)); } catch { /* ignore */ }
    $("verify-key").value = ""; $("acct-key").value = "";
    refreshKeyStatus();
    showResult(status("good", action === "revoke" ? "Key revoked. Enroll again to get a new one." : "Account deleted"),
      trace(r.meta, [
        ["model", "Checked that this finger and key match first, so nobody else can do this."],
        ["sqlite", action === "revoke"
          ? `UPDATE users SET template = NULL, status = 'revoked' WHERE user_id = '${u}'`
          : `DELETE FROM users WHERE user_id = '${u}';  DELETE FROM attempts WHERE user_id = '${u}'`],
      ]));
  });
  $("revoke-btn").addEventListener("click", acct("revoke"));
  $("delete-btn").addEventListener("click", acct("delete"));
}

// ---------------------------------------------------------------- 2. Breach Lab
const lab = { id: null, alice: null, stolen: null };

function setStep(n, state) { $(`step-${n}`).dataset.state = state; }
function labError(outId) {
  return (e) => $(outId).replaceChildren(status("bad", e.message));
}
function labReset() {
  Object.assign(lab, { id: null, alice: null, stolen: null });
  ["out-1", "out-2", "out-3"].forEach((id) => $(id).replaceChildren());
  $("lab-enroll").disabled = false;
  $("lab-steal").disabled = true;
  $("lab-revoke").disabled = true;
  setStep(1, "active"); setStep(2, "locked"); setStep(3, "locked");
}

async function labEnroll() {
  const form = { image: await sampleFile(1), service: "bank" };
  if (lab.id) form.lab_id = lab.id;
  const r = await api("POST", "/v1/demo/lab/enroll", { form });
  lab.id = r.data.lab_id;
  return r;
}

function setupLab() {
  $("lab-reset").addEventListener("click", labReset);

  $("lab-enroll").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const r = await labEnroll();
    lab.alice = r.data;
    $("out-1").replaceChildren(
      el("div", { class: "pair" },
        el("div", {}, el("h4", { text: "Stored in the bank's database" }), heatmap(r.data.template, "Template")),
        el("div", { class: "phone" }, el("h4", { text: "On Alice's phone" }),
          el("span", { class: "token", text: r.data.key_token }),
          el("p", { class: "hint", text: "Without this key the template is just 256 meaningless numbers." }))),
      trace(r.meta, [
        ["model", "Fingerprint + new key → 256-number template (the grid on the left)."],
        ["sqlite", `INSERT INTO users (user_id, template, key_version) VALUES ('${r.data.user_id}', <256 numbers>, 1)`],
      ]));
    $("lab-enroll").disabled = true;
    setStep(1, "done"); setStep(2, "active");
    $("lab-steal").disabled = false;
  }, labError("out-1")));

  $("lab-steal").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    const dump = await api("GET", `/v1/demo/lab/${lab.id}/dump`);
    lab.stolen = dump.data.rows.find((x) => x.service === "bank").template;
    const r = await api("POST", `/v1/demo/lab/${lab.id}/replay`, { json: { service: "bank", template: lab.stolen } });
    $("out-2").replaceChildren(
      el("div", { class: "term" },
        el("div", {}, el("span", { class: "p", text: "hacker$ " }), "SELECT * FROM users;"),
        el("div", { class: "c", text: `→ 1 row: ${lab.alice.user_id}, template [${lab.stolen.slice(0, 3).map((v) => v.toFixed(3)).join(", ")}, …]` }),
        el("div", {}, "keys found: ", el("span", { class: "none", text: "0" }))),
      meter(r.data.score, { goodWhenMatch: false, caption: "Hacker got in" }),
      el("p", { class: "hint", text: "A stolen template matches itself, with any system. The question is what happens next." }));
    $("lab-steal").disabled = true;
    setStep(2, "done"); setStep(3, "active");
    $("lab-revoke").disabled = false;
  }, labError("out-2")));

  $("lab-revoke").addEventListener("click", (e) => busy(e.currentTarget, async () => {
    await api("POST", `/v1/demo/lab/${lab.id}/revoke`, { json: { service: "bank" } });
    const fresh = await labEnroll();
    const r = await api("POST", `/v1/demo/lab/${lab.id}/replay`, { json: { service: "bank", template: lab.stolen } });
    $("out-3").replaceChildren(
      el("div", { class: "pair" },
        el("div", {}, el("h4", { text: "Stolen copy (old key)" }), heatmap(lab.stolen, "Stolen")),
        el("div", {}, el("h4", { text: "New template (new key)" }), heatmap(fresh.data.template, "New"))),
      meter(r.data.score, { goodWhenMatch: false, caption: "Hacker blocked: the stolen copy is worthless" }),
      el("p", { class: "hint", text: "Same finger, new key, completely different numbers. Alice's fingerprint never changed." }),
      trace(r.meta, [
        ["sqlite", `UPDATE users SET template = NULL, status = 'revoked' WHERE user_id = '${lab.alice.user_id}'`],
        ["sqlite", `UPDATE users SET template = <new 256 numbers>, key_version = ${fresh.data.key_version} WHERE user_id = '${lab.alice.user_id}'`],
        ["fastapi", `Stolen template vs stored one: ${r.data.score.toFixed(3)} < ${r.data.threshold.toFixed(3)} → rejected.`],
      ]));
    $("lab-revoke").disabled = true;
    setStep(3, "done");
  }, labError("out-3")));
}

// ---------------------------------------------------------------- 3. Database view
function cell(v) { return el("td", { text: v }); }
async function refreshDb() {
  if (!DEMO) return;
  try {
    const { data } = await api("GET", "/v1/demo/db");
    $("db-file").textContent = `📄 ${data.file}`;
    $("users-count").textContent = `${data.counts.users} rows · columns: ${data.columns.users.join(", ")}`;
    $("attempts-count").textContent = `${data.counts.attempts} rows`;
    const now = Date.now() / 1000;
    $("users-tbl").replaceChildren(
      el("tr", {}, ["user_id", "status", "key_version", "template"].map((h) => el("th", { text: h }))),
      ...(data.users.length ? data.users.map((u) => el("tr", { class: now - u.updated_at < 6 ? "fresh" : "" },
        cell(u.user_id), cell(u.status), cell(String(u.key_version)),
        cell(u.template ? `[${u.template.map((v) => v.toFixed(3)).join(", ")}, …] ${u.template_bytes} bytes` : "NULL")))
        : [el("tr", {}, el("td", { colspan: "4", class: "hint", text: "empty: enroll someone above" }))]));
    $("attempts-tbl").replaceChildren(
      el("tr", {}, ["user_id", "kind", "score", "accepted"].map((h) => el("th", { text: h }))),
      ...(data.attempts.length ? data.attempts.map((a) => el("tr", { class: now - a.ts < 6 ? "fresh" : "" },
        cell(a.user_id), cell(a.kind), cell(a.score == null ? "" : a.score.toFixed(3)),
        cell(a.accepted == null ? "" : a.accepted ? "1" : "0")))
        : [el("tr", {}, el("td", { colspan: "4", class: "hint", text: "empty" }))]));
  } catch { /* best effort */ }
}

// ---------------------------------------------------------------- boot
document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".slot").forEach((s) => { slots[s.dataset.slot] = new Slot(s); });
  setupTry();
  setupLab();
  $("db-refresh").addEventListener("click", refreshDb);
  try {
    const h = await (await fetch("/health")).json();
    THRESHOLD = h.threshold ?? THRESHOLD;
    $("apikey-box").hidden = !h.auth_required;
    $("runtime").textContent = `Running: FastAPI ${h.in_docker ? "inside a Docker container" : "(not in Docker)"} · SQLite database · API v${h.version}`;
    DEMO = !!h.demo_routes;
    document.querySelectorAll(".demo-only").forEach((n) => { n.hidden = !DEMO; });
    $("built-num").textContent = DEMO ? "4" : "2";
    refreshDb();
  } catch { /* server down: requests will say so */ }
});
