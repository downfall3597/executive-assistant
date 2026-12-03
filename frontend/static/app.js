const CONVERSATION_ID_KEY = "ea_conversation_id";
const BRIEF_POLL_MS = 60000;
const HISTORY_KEY = "ea_chat_history_v1";
const WELCOME_MESSAGE =
  "Hi! I'm your executive assistant. Ask me about your calendar or email, or ask me to " +
  "create, update, send, or clean up something for you.";

const briefCard = document.getElementById("brief-card");
const briefContent = document.getElementById("brief-content");
const chatWidget = document.getElementById("chat-widget");
const chatToggle = document.getElementById("chat-toggle");
const chatClose = document.getElementById("chat-close");
const chatNew = document.getElementById("chat-new");
const chatPanel = document.getElementById("chat-panel");
const chatLog = document.getElementById("chat-log");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");

// ---- Conversation id (= the backend's LangGraph thread_id) ----
// Kept in localStorage, not a hardcoded constant, specifically so "New Chat" can swap it for a
// fresh one - the backend treats whatever string we send as the thread to load/extend, so a new
// id is all it takes to start a genuinely empty conversation server-side (no backend change
// needed for this at all).

function getConversationId() {
  let id = localStorage.getItem(CONVERSATION_ID_KEY);
  if (!id) {
    id = "default";
    localStorage.setItem(CONVERSATION_ID_KEY, id);
  }
  return id;
}

function startNewConversation() {
  const newId =
    (window.crypto && crypto.randomUUID && crypto.randomUUID()) ||
    `chat-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  localStorage.setItem(CONVERSATION_ID_KEY, newId);
  localStorage.removeItem(HISTORY_KEY);
  chatLog.innerHTML = "";
  addMessage("assistant", WELCOME_MESSAGE, { persist: false });
  chatInput.focus();
}

// ---- Today's brief ----

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

// Deliberately tiny, hand-rolled markdown -> HTML for the brief card: just enough for the
// shapes the LLM actually produces (### headers, - bullets, **bold**). No CDN dependency, no
// build step, by design for this project.
function renderMarkdown(raw) {
  const lines = escapeHtml(raw).split("\n");
  let html = "";
  let inList = false;

  const closeList = () => {
    if (inList) {
      html += "</ul>";
      inList = false;
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith("### ")) {
      closeList();
      html += `<h3>${inlineMd(trimmed.slice(4))}</h3>`;
    } else if (trimmed.startsWith("- ")) {
      if (!inList) {
        html += "<ul>";
        inList = true;
      }
      html += `<li>${inlineMd(trimmed.slice(2))}</li>`;
    } else if (trimmed === "") {
      closeList();
    } else {
      closeList();
      html += `<p>${inlineMd(trimmed)}</p>`;
    }
  }
  closeList();
  return html;
}

function inlineMd(text) {
  return text.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
}

async function loadBrief() {
  try {
    const res = await fetch("/api/brief/today");
    const data = await res.json();
    if (data.status === "ready") {
      briefContent.innerHTML = renderMarkdown(data.content_markdown || "");
      briefCard.classList.remove("hidden");
    }
  } catch (err) {
    console.error("Failed to load brief", err);
  }
}

// ---- Chat widget open/close ----

function openChat() {
  chatPanel.classList.remove("hidden");
  chatToggle.setAttribute("aria-label", "Close chat");
  chatInput.focus();
  if (chatLog.children.length === 0) {
    addMessage("assistant", WELCOME_MESSAGE, { persist: false });
  }
  chatLog.scrollTop = chatLog.scrollHeight;
}

function closeChat() {
  chatPanel.classList.add("hidden");
  chatToggle.setAttribute("aria-label", "Open chat");
}

chatToggle.addEventListener("click", () => {
  chatPanel.classList.contains("hidden") ? openChat() : closeChat();
});
chatClose.addEventListener("click", closeChat);
chatNew.addEventListener("click", startNewConversation);

// ---- Chat history persistence (client-side only - see README for why there's no
// server-side /api/chat/history endpoint in v1; the backend already persists the real
// conversation state per thread_id via the LangGraph checkpointer, this just keeps the
// *rendered* bubbles across a page reload for a smoother widget feel) ----

function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveHistory(history) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(-50)));
  } catch {
    /* localStorage unavailable - degrade silently, history just won't persist */
  }
}

function restoreHistory() {
  const history = loadHistory();
  for (const { role, text } of history) {
    addMessage(role, text, { persist: false });
  }
  if (history.length > 0) {
    chatLog.scrollTop = chatLog.scrollHeight;
  }
}

function appendToHistory(role, text) {
  const history = loadHistory();
  history.push({ role, text });
  saveHistory(history);
}

// ---- Rendering ----

function addMessage(role, text, { persist = true } = {}) {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const avatar = document.createElement("span");
  avatar.className = "msg-avatar";
  avatar.textContent = role === "user" ? "🧑" : "🤖";

  const bubble = document.createElement("div");
  bubble.className = "msg";
  bubble.textContent = text;

  row.appendChild(avatar);
  row.appendChild(bubble);
  chatLog.appendChild(row);
  chatLog.scrollTop = chatLog.scrollHeight;

  if (persist) {
    appendToHistory(role, text);
  }
  return bubble;
}

function addTypingIndicator() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";

  const avatar = document.createElement("span");
  avatar.className = "msg-avatar";
  avatar.textContent = "🤖";

  const bubble = document.createElement("div");
  bubble.className = "msg";
  bubble.innerHTML = '<span class="typing-dots"><span></span><span></span><span></span></span>';

  row.appendChild(avatar);
  row.appendChild(bubble);
  chatLog.appendChild(row);
  chatLog.scrollTop = chatLog.scrollHeight;
  return bubble;
}

// ---- Sending messages ----

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = chatInput.value.trim();
  if (!text) return;

  addMessage("user", text);
  chatInput.value = "";
  chatInput.disabled = true;
  const pending = addTypingIndicator();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, conversation_id: getConversationId() }),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `Request failed (${res.status})`);
    }
    const data = await res.json();
    pending.textContent = data.reply;
    appendToHistory("assistant", data.reply);
  } catch (err) {
    const message = `Error: ${err.message}`;
    pending.textContent = message;
    appendToHistory("assistant", message);
  } finally {
    chatInput.disabled = false;
    chatInput.focus();
    chatLog.scrollTop = chatLog.scrollHeight;
  }
});

// ---- Init ----

restoreHistory();
loadBrief();
setInterval(loadBrief, BRIEF_POLL_MS);
