const form = document.querySelector("form");
const question = document.querySelector("#question");
const submit = form.querySelector("button");
const statusLine = document.querySelector("#status");
const article = document.querySelector("article");
const answer = document.querySelector("#answer");
const answerLabel = document.querySelector("#answer-label");
const sources = document.querySelector("#sources");
const characterCount = document.querySelector("#character-count");
const submitLabel = submit.querySelector("span");
const newSearch = document.querySelector("#new-search");
const historyList = document.querySelector("#history-list");
const historyEmpty = document.querySelector("#history-empty");
const historyClear = document.querySelector("#history-clear");

// L'historique reste dans ce navigateur : rouvrir une réponse n'appelle pas l'API.
const HISTORY_KEY = "de-rag-history-v1";
const HISTORY_LIMIT = 50;
let history = loadHistory();
let activeHistoryId = null;
let busy = false;

function loadHistory() {
  try {
    const saved = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    return Array.isArray(saved)
      ? saved.filter(e => e && typeof e.question === "string" && typeof e.answer === "string"
          && Array.isArray(e.citations))
      : [];
  } catch {
    return [];
  }
}

function saveHistory() {
  // Si le stockage est plein, on retire les entrées les plus anciennes.
  while (true) {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
      return;
    } catch {
      if (history.length <= 1) return;
      history = history.slice(0, -1);
    }
  }
}

function addToHistory(text, result) {
  const entry = {
    id: Date.now().toString(36) + Math.random().toString(36).slice(2, 7),
    question: text,
    answer: result.answer,
    citations: result.citations,
    out_of_scope: Boolean(result.out_of_scope),
    askedAt: new Date().toISOString(),
  };
  history = [entry, ...history.filter(e => e.question !== text)].slice(0, HISTORY_LIMIT);
  activeHistoryId = entry.id;
  saveHistory();
  renderHistory();
}

const relativeTime = new Intl.RelativeTimeFormat("fr", {numeric: "auto"});

function formatWhen(iso) {
  const date = new Date(iso);
  const minutes = Math.round((Date.now() - date.getTime()) / 60000);
  if (!Number.isFinite(minutes)) return "";
  if (minutes < 1) return "à l’instant";
  if (minutes < 60) return relativeTime.format(-minutes, "minute");
  if (minutes < 1440) return relativeTime.format(-Math.round(minutes / 60), "hour");
  if (minutes < 10080) return relativeTime.format(-Math.round(minutes / 1440), "day");
  return date.toLocaleDateString("fr-FR", {day: "numeric", month: "short", year: "numeric"});
}

function renderHistory() {
  historyList.replaceChildren();
  for (const entry of history) {
    const item = document.createElement("li");
    item.className = "history-item" + (entry.id === activeHistoryId ? " is-active" : "");

    const open = document.createElement("button");
    open.type = "button";
    open.className = "history-open";
    open.disabled = busy;
    const text = document.createElement("span");
    text.className = "history-question";
    text.textContent = entry.question;
    const when = document.createElement("time");
    when.className = "history-time";
    when.dateTime = entry.askedAt;
    when.textContent = formatWhen(entry.askedAt);
    open.append(text, when);
    open.addEventListener("click", () => openHistoryEntry(entry));

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "history-delete";
    remove.disabled = busy;
    remove.textContent = "×";
    remove.setAttribute("aria-label", "Supprimer de l’historique : " + entry.question);
    remove.title = "Supprimer";
    remove.addEventListener("click", () => {
      history = history.filter(e => e.id !== entry.id);
      if (activeHistoryId === entry.id) activeHistoryId = null;
      saveHistory();
      renderHistory();
    });

    item.append(open, remove);
    historyList.append(item);
  }
  historyEmpty.hidden = history.length > 0;
  historyClear.hidden = history.length === 0;
  historyClear.disabled = busy;
}

function openHistoryEntry(entry) {
  activeHistoryId = entry.id;
  question.value = entry.question;
  characterCount.textContent = question.value.length + " / 2000";
  statusLine.classList.remove("is-error");
  showAnswer(entry);
  statusLine.textContent = "Réponse enregistrée " + formatWhen(entry.askedAt) + ".";
  renderHistory();
  article.scrollIntoView({behavior: "smooth", block: "start"});
}

historyClear.addEventListener("click", () => {
  if (!confirm("Effacer tout l’historique de ce navigateur ?")) return;
  history = [];
  activeHistoryId = null;
  saveHistory();
  renderHistory();
});

renderHistory();

function resetSearch() {
  activeHistoryId = null;
  renderHistory();
  question.value = "";
  characterCount.textContent = "0 / 2000";
  article.hidden = true;
  summaryCard.hidden = true;
  statusLine.textContent = "";
  statusLine.classList.remove("is-error");
  question.focus();
}

newSearch.addEventListener("click", resetSearch);

document.querySelectorAll(".suggestion-card").forEach(card => {
  card.addEventListener("click", () => {
    question.value = card.dataset.prompt;
    characterCount.textContent = question.value.length + " / 2000";
    question.focus();
  });
});

question.addEventListener("input", () => {
  characterCount.textContent = question.value.length + " / 2000";
});

document.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    question.focus();
  }
});

function sourceLink(citation, label) {
  const item = document.createElement(/^https?:\/\//i.test(citation.source_url || "") ? "a" : "span");
  item.textContent = label;
  if (item.tagName === "A") {
    item.href = citation.source_url;
    item.target = "_blank";
    item.rel = "noopener noreferrer";
  }
  return item;
}

const summaryCard = document.querySelector("#summary-card");
const summaryBody = document.querySelector("#summary");
const summaryMeta = document.querySelector("#summary-meta");
const summarySources = document.querySelector("#summary-sources");

// Texte du modèle : `code`, **gras** et marqueurs [S1] cliquables, sans HTML injecté.
function renderText(container, text, citations) {
  container.replaceChildren();
  for (const token of text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*|\[S\d+(?:\s*,\s*S\d+)*\])/g)) {
    if (token.startsWith("`") && token.endsWith("`") && token.length > 1) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      container.append(code);
    } else if (token.startsWith("**") && token.endsWith("**") && token.length > 3) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      container.append(strong);
    } else if (/^\[S\d/.test(token)) {
      for (const id of token.match(/S\d+/g)) {
        container.append(citations.has(id) ? sourceLink(citations.get(id), "[" + id + "]") : "[" + id + "]");
      }
    } else {
      container.append(token);
    }
  }
}

function renderSources(section, citations, withSummaries) {
  const list = section.querySelector("ul");
  list.replaceChildren();
  const offered = new Set();
  for (const c of citations.values()) {
    const row = document.createElement("li");
    const ref = document.createElement("span");
    ref.className = "ref";
    ref.textContent = c.source_id + " · ";
    row.append(ref, sourceLink(c, c.title + (c.page_number ? " · p. " + c.page_number : "")));
    if (withSummaries && c.document_id && !offered.has(c.document_id)) {
      offered.add(c.document_id);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "summarize-button";
      button.textContent = "Résumer";
      button.disabled = busy;
      button.setAttribute("aria-label", "Résumer le document : " + c.title);
      button.addEventListener("click", () => summarizeDocument(c.document_id, c.title));
      row.append(button);
    }
    list.append(row);
  }
  section.hidden = citations.size === 0;
}

function showAnswer(result) {
  const citations = new Map(result.citations.map(c => [c.source_id, c]));
  // Question jugée hors corpus par le détecteur : réponse donnée sans appel au LLM.
  answerLabel.classList.toggle("is-out", Boolean(result.out_of_scope));
  answerLabel.querySelector("span").textContent = result.out_of_scope
    ? "HORS CORPUS · SANS APPEL AU LLM"
    : "SOURCES VÉRIFIABLES";
  renderText(answer, result.answer, citations);
  renderSources(sources, citations, true);
  summaryCard.hidden = true;
  article.hidden = false;
}

function setBusy(value) {
  busy = value;
  submit.disabled = value;
  newSearch.disabled = value;
  question.readOnly = value;
  document.querySelectorAll(".suggestion-card, .summarize-button").forEach(button => {
    button.disabled = value;
  });
  if (value) statusLine.setAttribute("aria-busy", "true");
  else statusLine.removeAttribute("aria-busy");
  renderHistory();
}

async function summarizeDocument(documentId, title) {
  if (busy) return;
  setBusy(true);
  statusLine.classList.remove("is-error");
  statusLine.textContent = "Résumé de « " + title + " » en cours…";
  try {
    const response = await fetch("/api/summary", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({document_id: documentId})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    const citations = new Map(result.citations.map(c => [c.source_id, c]));
    renderText(summaryBody, result.summary, citations);
    renderSources(summarySources, citations, false);
    summaryMeta.textContent = result.title + " · " + result.passages_used + " passage"
      + (result.passages_used > 1 ? "s" : "") + " sur " + result.passages_total;
    summaryCard.hidden = false;
    summaryCard.scrollIntoView({behavior: "smooth", block: "start"});
    statusLine.textContent = result.cached
      ? "Résumé disponible (déjà en cache : aucune requête envoyée)."
      : "Résumé disponible.";
  } catch (error) {
    statusLine.textContent = error.message || "Impossible de joindre le service.";
    statusLine.classList.add("is-error");
  } finally {
    setBusy(false);
  }
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (submit.disabled || !question.value.trim()) return;
  activeHistoryId = null;
  setBusy(true);
  const asked = question.value.trim();
  article.hidden = true;
  summaryCard.hidden = true;
  statusLine.classList.remove("is-error");
  statusLine.textContent = "Recherche dans le corpus et rédaction de la réponse…";
  submitLabel.textContent = "Recherche…";
  try {
    const response = await fetch("/api/question", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: asked})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    showAnswer(result);
    addToHistory(asked, result);
    statusLine.textContent = "Réponse disponible.";
  } catch (error) {
    statusLine.textContent = error.message || "Impossible de joindre le service.";
    statusLine.classList.add("is-error");
  } finally {
    setBusy(false);
    submitLabel.textContent = "Rechercher";
  }
});

const sidebar = document.querySelector("#research-sidebar");
const sidebarToggle = document.querySelector("#sidebar-toggle");
const mobileLayout = matchMedia("(max-width: 700px)");

function setSidebar(open) {
  sidebar.hidden = !open;
  const label = open ? "Masquer le menu" : "Afficher le menu";
  sidebarToggle.setAttribute("aria-expanded", String(open));
  sidebarToggle.setAttribute("aria-label", label);
  sidebarToggle.title = label;
}

setSidebar(!mobileLayout.matches);
mobileLayout.addEventListener("change", () => setSidebar(!mobileLayout.matches));
sidebarToggle.addEventListener("click", () => setSidebar(sidebar.hidden));
sidebar.addEventListener("click", event => {
  if (mobileLayout.matches && event.target.closest("#new-search, .history-open")) setSidebar(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && mobileLayout.matches && !sidebar.hidden) {
    setSidebar(false);
    sidebarToggle.focus();
  }
});
