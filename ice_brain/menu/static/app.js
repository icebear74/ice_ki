"use strict";
const el = id => document.getElementById(id);
let modules = [];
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
  for (const id of ["menu", "admin", "logout"]) el(id).hidden = true;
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
    description.textContent = module.allowed ? module.reason : "Nicht freigeschaltet.";
    card.append(title, description);
    el("cards").append(card);
  }
  el("admin").hidden = !user.is_admin;
  if (user.is_admin) await loadUsers();
}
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
