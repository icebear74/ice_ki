"use strict";
const el = id => document.getElementById(id);
let modules = [];
let refreshTimer = null;
async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options, headers: { "Content-Type": "application/json", ...options.headers }
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail || "Anfrage fehlgeschlagen.");
  return body;
}
function report(error) { el("status").textContent = error.message; }
function loggedOut() {
  clearInterval(refreshTimer);
  refreshTimer = null;
  for (const id of ["menu", "admin", "logout", "downloads", "config"]) el(id).hidden = true;
  el("config-list").replaceChildren();
  el("download-list").replaceChildren();
  el("login").hidden = false;
  el("identity").textContent = "";
}
async function loadPermissions() {
  const userId = el("users").value;
  el("permissions").replaceChildren();
  if (!userId) return;
  const grants = await api(`/api/admin/users/${userId}/permissions`);
  for (const module of modules) {
    const group = document.createElement("fieldset");
    const title = document.createElement("legend");
    title.textContent = module.name;
    group.append(title);
    for (const [capability, name] of [["use", "Benutzen"], ["advanced", "Erweitert"], ["manage", "Verwalten"]]) {
      const label = document.createElement("label");
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = grants.some(g => g.module === module.id && g.capability === capability);
      checkbox.addEventListener("change", async () => {
        checkbox.disabled = true;
        try {
          await api(`/api/admin/users/${userId}/permissions`, { method: "PUT", body: JSON.stringify({
            module: module.id, capability, enabled: checkbox.checked
          }) });
        } catch (error) { checkbox.checked = !checkbox.checked; report(error); }
        finally { checkbox.disabled = false; }
      });
      label.append(checkbox, document.createTextNode(` ${name}`));
      group.append(label);
    }
    el("permissions").append(group);
  }
}
async function loadUsers() {
  const users = await api("/api/admin/users");
  el("users").replaceChildren();
  for (const user of users) {
    const option = document.createElement("option");
    option.value = user.id;
    option.textContent = user.username;
    el("users").append(option);
  }
  await loadPermissions();
}
async function showMenu() {
  const user = await api("/api/me");
  modules = await api("/api/modules");
  el("identity").textContent = user.username;
  el("login").hidden = true;
  el("menu").hidden = el("logout").hidden = false;
  el("cards").replaceChildren();
  for (const module of modules) {
    const card = document.createElement("button");
    card.className = "card" + (module.state === "ready" ? " ready" : "");
    card.disabled = !module.allowed || !module.available;
    const title = document.createElement("h3");
    title.textContent = module.name;
    const description = document.createElement("p");
    description.textContent = module.allowed
      ? (module.models_ready ? "Modelldateien bereit. " : "") + module.reason
      : "Nicht freigeschaltet.";
    card.append(title, description);
    el("cards").append(card);
  }
  el("admin").hidden = !user.is_admin;
  el("downloads").hidden = el("config").hidden = !user.is_admin;
  if (user.is_admin) {
    await Promise.all([loadUsers(), loadDownloads(), loadConfig()]);
    clearInterval(refreshTimer);
    refreshTimer = setInterval(() => {
      if (!document.hidden) loadDownloads().catch(report);
    }, 2000);
  }
}
async function loadDownloads() {
  const jobs = await api("/api/admin/downloads");
  const labels = { missing: "Fehlt", queued: "Wartet", downloading: "Laedt",
    verifying: "Prueft", ready: "Geprueft", error: "Fehler", cancelled: "Abgebrochen" };
  el("download-list").replaceChildren();
  for (const job of jobs) {
    const row = document.createElement("div");
    row.className = "download-row";
    const title = document.createElement("h3");
    title.textContent = job.name;
    const status = document.createElement("p");
    const mib = value => ((value || 0) / 1048576).toFixed(1);
    status.textContent = `${labels[job.state] || job.state}: ${mib(job.completed)} MiB`
      + (job.total != null ? ` / ${mib(job.total)} MiB` : " (Gesamtgroesse noch unbekannt)")
      + (job.file ? ` - ${job.file}` : "");
    row.append(title, status);
    if (job.total > 0) {
      const progress = document.createElement("progress");
      progress.max = job.total;
      progress.value = job.completed || 0;
      progress.setAttribute("aria-label", `Download ${job.name}`);
      row.append(progress);
    }
    if (job.error) {
      const error = document.createElement("p");
      error.textContent = job.error;
      row.append(error);
    }
    const active = ["queued", "downloading", "verifying"].includes(job.state);
    const button = document.createElement("button");
    button.textContent = active ? "Download abbrechen" : job.state === "ready" ? "Erneut pruefen" : "Vorladen";
    button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        await api(`/api/admin/downloads/${encodeURIComponent(job.id)}` + (active ? "/cancel" : ""), { method: "POST" });
        await loadDownloads();
      } catch (error) { report(error); button.disabled = false; }
    });
    row.append(button);
    el("download-list").append(row);
  }
}
async function loadConfig() {
  const items = await api("/api/admin/config");
  el("config-list").replaceChildren();
  for (const item of items) {
    const form = document.createElement("form");
    const label = document.createElement("label");
    label.textContent = item.name;
    const input = document.createElement("input");
    input.type = "password";
    input.autocomplete = "new-password";
    input.maxLength = 8192;
    input.placeholder = item.configured ? "******** (gespeichert)" : "API-Key";
    label.append(input);
    const save = document.createElement("button");
    save.textContent = "Speichern";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Entfernen";
    remove.disabled = !item.configured;
    async function update(value) {
      await api(`/api/admin/config/${encodeURIComponent(item.service)}`, {
        method: "PUT", body: JSON.stringify({ value })
      });
      input.value = "";
      await loadConfig();
    }
    form.addEventListener("submit", async event => {
      event.preventDefault();
      save.disabled = true;
      try { await update(input.value); }
      catch (error) { report(error); save.disabled = false; }
    });
    remove.addEventListener("click", () => update(null).catch(report));
    form.append(label, save, remove);
    el("config-list").append(form);
  }
}
el("download-all").addEventListener("click", async () => {
  el("download-all").disabled = true;
  try {
    const jobs = await api("/api/admin/downloads");
    for (const job of jobs.filter(item => ["missing", "error", "cancelled"].includes(item.state))) {
      await api(`/api/admin/downloads/${encodeURIComponent(job.id)}`, { method: "POST" });
    }
    await loadDownloads();
  } catch (error) { report(error); }
  finally { el("download-all").disabled = false; }
});
el("login").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.target.querySelector("button");
  button.disabled = true;
  try {
    await api("/api/login", { method: "POST", body: JSON.stringify(Object.fromEntries(new FormData(event.target))) });
    event.target.reset();
    el("status").textContent = "";
    await showMenu();
  } catch (error) { report(error); }
  finally { button.disabled = false; }
});
el("logout").addEventListener("click", async () => {
  try { await api("/api/logout", { method: "POST" }); loggedOut(); }
  catch (error) { report(error); }
});
el("users").addEventListener("change", () => loadPermissions().catch(report));
el("new-user").addEventListener("submit", async event => {
  event.preventDefault();
  try {
    await api("/api/admin/users", { method: "POST", body: JSON.stringify(Object.fromEntries(new FormData(event.target))) });
    event.target.reset();
    await loadUsers();
  } catch (error) { report(error); }
});
api("/api/me").then(showMenu).catch(error => {
  loggedOut();
  if (error.message !== "Bitte anmelden." && error.message !== "Sitzung abgelaufen.") report(error);
});
