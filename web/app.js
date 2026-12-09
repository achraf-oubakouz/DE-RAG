const form = document.querySelector("form");
const question = document.querySelector("#question");
const submit = form.querySelector("button");
const statusLine = document.querySelector("#status");
const article = document.querySelector("article");
const answer = document.querySelector("#answer");
const sources = document.querySelector("#sources");
const characterCount = document.querySelector("#character-count");
const submitLabel = submit.querySelector("span");
const newSearch = document.querySelector("#new-search");

function resetSearch() {
  question.value = "";
  characterCount.textContent = "0 / 2000";
  article.hidden = true;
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

function showAnswer(result) {
  const citations = new Map(result.citations.map(c => [c.source_id, c]));
  answer.replaceChildren();
  for (const token of result.answer.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*|\[S\d+(?:\s*,\s*S\d+)*\])/g)) {
    if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      answer.append(code);
    } else if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      answer.append(strong);
    } else if (/^\[S\d/.test(token)) {
      for (const id of token.match(/S\d+/g)) {
        answer.append(citations.has(id) ? sourceLink(citations.get(id), "[" + id + "]") : "[" + id + "]");
      }
    } else {
      answer.append(token);
    }
  }
  const list = sources.querySelector("ul");
  list.replaceChildren();
  for (const c of citations.values()) {
    const row = document.createElement("li");
    const ref = document.createElement("span");
    ref.className = "ref";
    ref.textContent = c.source_id + " · ";
    row.append(ref, sourceLink(c, c.title + (c.page_number ? " · p. " + c.page_number : "")));
    list.append(row);
  }
  sources.hidden = citations.size === 0;
  article.hidden = false;
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (submit.disabled || !question.value.trim()) return;
  submit.disabled = true;
  newSearch.disabled = true;
  document.querySelectorAll(".suggestion-card").forEach(card => {
    card.disabled = true;
  });
  question.readOnly = true;
  article.hidden = true;
  statusLine.classList.remove("is-error");
  statusLine.textContent = "Recherche dans le corpus et rédaction de la réponse…";
  statusLine.setAttribute("aria-busy", "true");
  submitLabel.textContent = "Recherche…";
  try {
    const response = await fetch("/api/question", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: question.value.trim()})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    showAnswer(result);
    statusLine.textContent = "Réponse disponible.";
  } catch (error) {
    statusLine.textContent = error.message || "Impossible de joindre le service.";
    statusLine.classList.add("is-error");
  } finally {
    submit.disabled = false;
    newSearch.disabled = false;
    document.querySelectorAll(".suggestion-card").forEach(card => {
      card.disabled = false;
    });
    question.readOnly = false;
    submitLabel.textContent = "Rechercher";
    statusLine.removeAttribute("aria-busy");
  }
});
