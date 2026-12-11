// RevoPrint web page. The key lives in this browser (localStorage), standing in for a
// phone keystore or a smart card. It is only sent to the server inside a sign-in request.
"use strict";

const $ = (id) => document.getElementById(id);
const keyName = (uid) => `revoprint.key.${uid}`;
const UID_RE = /^[A-Za-z0-9_.-]{1,64}$/;

function uid() {
  const v = $("uid").value.trim();
  if (!UID_RE.test(v)) throw new Error("User ID: letters, digits, '.', '_' or '-' only.");
  return v;
}

function storedKey(u) { try { return localStorage.getItem(keyName(u)); } catch { return null; } }

function refreshKeyStatus() {
  const v = $("uid").value.trim();
  const k = UID_RE.test(v) ? storedKey(v) : null;
  $("key-status").textContent = !v ? "" :
    k ? "This browser holds a key for this user." : "No key for this user in this browser.";
  if (k) { $("verify-key").value = k; $("acct-key").value = k; }
}

function show(kind, title, lines = [], token = null) {
  const box = $("result");
  box.hidden = false;
  box.className = `result ${kind}`;
  box.replaceChildren();
  const t = document.createElement("strong");
  t.textContent = title;
  box.append(t);
  if (token) {
    const code = document.createElement("div");
    code.className = "token";
    code.textContent = token;
    const copy = document.createElement("button");
    copy.textContent = "Copy key";
    copy.addEventListener("click", () => navigator.clipboard?.writeText(token));
    box.append(code, document.createElement("br"), copy);
  }
  for (const line of lines) {
    const p = document.createElement("p");
    p.className = "hint";
    p.textContent = line;
    box.append(p);
  }
}

async function call(path, form) {
  const headers = {};
  const k = $("apikey").value.trim();
  if (k) headers["X-API-Key"] = k;
  const res = await fetch(path, { method: "POST", body: form, headers });
  let body = null;
  try { body = await res.json(); } catch { /* not json */ }
  if (!res.ok) {
    const d = body?.detail;
    const msg = typeof d === "string" ? d : d?.error || (Array.isArray(d) ? d[0]?.msg : null);
    throw new Error(msg || `Request failed (${res.status})`);
  }
  return body;
}

function needImage(id) {
  const f = $(id).files[0];
  if (!f) throw new Error("Choose a fingerprint image first.");
  return f;
}

async function busy(btn, fn) {
  btn.disabled = true;
  try { await fn(); } catch (e) { show("bad", e.message); } finally { btn.disabled = false; }
}

function preview(inputId, imgId) {
  $(inputId).addEventListener("change", () => {
    const f = $(inputId).files[0];
    const img = $(imgId);
    if (img.src) URL.revokeObjectURL(img.src);
    img.hidden = !f;
    if (f) img.src = URL.createObjectURL(f);
  });
}

function selectTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) =>
    b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll(".tab").forEach((s) => { s.hidden = s.id !== `tab-${name}`; });
  $("result").hidden = true;
}

document.addEventListener("DOMContentLoaded", async () => {
  try {
    const h = await (await fetch("/health")).json();
    $("apikey-box").hidden = !h.auth_required;
  } catch { /* server down: requests will say so */ }

  preview("enroll-img", "enroll-prev");
  preview("verify-img", "verify-prev");
  preview("acct-img", "acct-prev");
  $("uid").addEventListener("input", refreshKeyStatus);
  document.querySelectorAll(".tabs button").forEach((b) =>
    b.addEventListener("click", () => selectTab(b.dataset.tab)));

  $("enroll-btn").addEventListener("click", (e) => busy(e.target, async () => {
    const u = uid();
    if (!$("consent").checked) throw new Error("Tick the consent box to enroll.");
    const form = new FormData();
    form.append("image", needImage("enroll-img"));
    form.append("consent", "true");
    const r = await call(`/v1/users/${encodeURIComponent(u)}/enroll`, form);
    if ($("remember").checked) { try { localStorage.setItem(keyName(u), r.key_token); } catch {} }
    refreshKeyStatus();
    show("ok", `Enrolled "${u}" (key version ${r.key_version})`, [
      "This is your key. The server does not keep it. " +
      ($("remember").checked ? "This browser saved it; copy it somewhere safe too."
                             : "Copy it now: you'll need it to sign in."),
    ], r.key_token);
  }));

  $("verify-btn").addEventListener("click", (e) => busy(e.target, async () => {
    const u = uid();
    const form = new FormData();
    form.append("image", needImage("verify-img"));
    form.append("key_token", $("verify-key").value.trim());
    const r = await call(`/v1/users/${encodeURIComponent(u)}/verify`, form);
    show(r.match ? "ok" : "bad", r.match ? `Signed in as "${u}"` : "Not a match",
         [`Score ${r.score.toFixed(3)} (needs ${r.threshold.toFixed(3)})`]);
  }));

  const acct = (action) => (e) => busy(e.target, async () => {
    const u = uid();
    if (action === "delete" && !confirm(`Delete "${u}" and everything stored about them?`)) return;
    const form = new FormData();
    form.append("image", needImage("acct-img"));
    form.append("key_token", $("acct-key").value.trim());
    await call(`/v1/users/${encodeURIComponent(u)}/${action}`, form);
    try { localStorage.removeItem(keyName(u)); } catch {}
    $("verify-key").value = ""; $("acct-key").value = "";
    refreshKeyStatus();
    show("ok", action === "revoke" ? "Key revoked" : "Account deleted",
         [action === "revoke" ? "Your old template is gone. Enroll again to get a new key."
                              : "Nothing about this user is stored any more."]);
  });
  $("revoke-btn").addEventListener("click", acct("revoke"));
  $("delete-btn").addEventListener("click", acct("delete"));
});
