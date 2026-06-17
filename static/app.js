const themeBtn = document.getElementById("themeToggle");
const THEME_KEY = "ilya_theme";

function setTheme(mode) {
  document.documentElement.setAttribute("data-theme", mode);
  localStorage.setItem(THEME_KEY, mode);
  if (themeBtn) themeBtn.textContent = mode === "dark" ? "Light" : "Dark";
}

setTheme(localStorage.getItem(THEME_KEY) || "light");

if (themeBtn) {
  themeBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    setTheme(current === "dark" ? "light" : "dark");
  });
}

const body = document.body;
const chat = document.getElementById("chat");
const form = document.getElementById("askForm");
const textarea = document.getElementById("q");
const sendBtn = document.getElementById("sendBtn");
const chips = document.getElementById("quickChips");
const pageLang = document.documentElement.lang || "en";
const sourcesLabel = body?.dataset.sourcesLabel || "Sources";
const confidenceLabel = body?.dataset.confidenceLabel || "Confidence";

function localizedText(english, arabic) {
  return pageLang === "ar" ? arabic : english;
}

function autoResize() {
  if (!textarea) return;
  textarea.style.height = "auto";
  textarea.style.height = Math.min(180, textarea.scrollHeight) + "px";
}

function scrollBottom() {
  if (!chat) return;
  chat.scrollTo({ top: chat.scrollHeight, behavior: "smooth" });
}

function renderSources(sources) {
  if (!Array.isArray(sources) || sources.length === 0) return null;

  const wrapper = document.createElement("div");
  wrapper.className = "sources";

  const label = document.createElement("span");
  label.className = "sources-label";
  label.textContent = `${sourcesLabel}:`;
  wrapper.appendChild(label);

  sources.forEach((source, index) => {
    const link = document.createElement("a");
    link.href = source.href;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = source.label;
    wrapper.appendChild(link);

    if (index !== sources.length - 1) {
      const sep = document.createElement("span");
      sep.className = "sep";
      sep.textContent = "•";
      wrapper.appendChild(sep);
    }
  });

  return wrapper;
}

function renderConfidence(confidence) {
  if (!confidence) return null;
  const pill = document.createElement("span");
  pill.className = `confidence-pill ${confidence}`;
  pill.textContent = `${confidenceLabel}: ${confidence}`;
  return pill;
}

function addRow(role, text, sources = [], confidence = "") {
  if (!chat) return;

  const row = document.createElement("div");
  row.className = `row ${role}`;

  const avatar = document.createElement("div");
  avatar.className = `avatar ${role}`;
  avatar.textContent = role === "user" ? "U" : "IY";

  const bubble = document.createElement("div");
  bubble.className = `bubble ${role}`;

  const message = document.createElement("div");
  message.className = "message-text";
  message.textContent = text;
  bubble.appendChild(message);

  if (role === "assistant" && confidence) {
    const meta = document.createElement("div");
    meta.className = "meta-row";
    const confidenceEl = renderConfidence(confidence);
    if (confidenceEl) meta.appendChild(confidenceEl);
    bubble.appendChild(meta);
  }

  if (role === "assistant") {
    const sourceEl = renderSources(sources);
    if (sourceEl) bubble.appendChild(sourceEl);
  }

  row.appendChild(avatar);
  row.appendChild(bubble);
  chat.appendChild(row);
  scrollBottom();
}

async function sendQuestion(question) {
  const text = (question || "").trim();
  if (!text) return;

  addRow("user", text);
  if (textarea) {
    textarea.value = "";
    autoResize();
  }
  if (sendBtn) sendBtn.disabled = true;

  const typingRow = document.createElement("div");
  typingRow.className = "row assistant";
  typingRow.innerHTML = `<div class="avatar assistant">IY</div><div class="bubble assistant"><div class="message-text">${localizedText("Ilya is thinking...", "إيلياء يفكر...")}</div></div>`;
  chat.appendChild(typingRow);
  scrollBottom();

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text, language: pageLang }),
    });

    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    typingRow.remove();
    addRow("assistant", data.answer || localizedText("No answer returned.", "لم تعد أي إجابة."), data.sources || [], data.confidence || "");
  } catch (error) {
    typingRow.remove();
    addRow(
      "assistant",
      localizedText(
        "I couldn't reach the server cleanly. Please try again.",
        "تعذر الوصول إلى الخادم بشكل سليم. حاول مرة أخرى."
      ),
      [],
      "low"
    );
  } finally {
    if (sendBtn) sendBtn.disabled = false;
  }
}

if (form) {
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    sendQuestion(textarea ? textarea.value : "");
  });
}

if (chips) {
  chips.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-q]");
    if (!button) return;
    sendQuestion(button.getAttribute("data-q") || "");
  });
}

if (textarea) {
  textarea.addEventListener("input", autoResize);
  autoResize();
}

scrollBottom();
