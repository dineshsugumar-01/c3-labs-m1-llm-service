(() => {
  const API_BASE = (window.APP_CONFIG && window.APP_CONFIG.API_BASE_URL) || "";

  const appShell = document.getElementById("appShell");
  const collapseSidebarBtn = document.getElementById("collapseSidebarBtn");
  const openSidebarBtn = document.getElementById("openSidebarBtn");
  const newChatBtn = document.getElementById("newChatBtn");
  const threadList = document.getElementById("threadList");
  const providerSelect = document.getElementById("providerSelect");
  const routePill = document.getElementById("routePill");
  const useCacheToggle = document.getElementById("useCacheToggle");
  const refreshStatusBtn = document.getElementById("refreshStatusBtn");
  const clearCacheBtn = document.getElementById("clearCacheBtn");
  const providerPills = document.getElementById("providerPills");
  const cacheStatsText = document.getElementById("cacheStatsText");
  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const themeIcon = document.getElementById("themeIcon");
  const themeLabel = document.getElementById("themeLabel");
  const wakeBanner = document.getElementById("wakeBanner");
  const chatScroll = document.getElementById("chatScroll");
  const welcomeView = document.getElementById("welcomeView");
  const messagesContainer = document.getElementById("messagesContainer");
  const composerForm = document.getElementById("composerForm");
  const promptInput = document.getElementById("promptInput");
  const modeChatBtn = document.getElementById("modeChatBtn");
  const modeDocsBtn = document.getElementById("modeDocsBtn");
  const modeExtractBtn = document.getElementById("modeExtractBtn");
  const modeHint = document.getElementById("modeHint");
  const sendBtn = document.getElementById("sendBtn");
  const sendIcon = document.getElementById("sendIcon");
  const stopIcon = document.getElementById("stopIcon");

  const STORAGE_THREADS = "c3_llm_threads_v2";
  const STORAGE_THEME = "c3_llm_theme_v1";

  let threads = loadThreads();
  let activeThreadId = null;
  let currentMode = "chat";
  let abortController = null;
  let wakeTimer = null;

  function loadThreads() {
    try {
      const raw = localStorage.getItem(STORAGE_THREADS);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed)
        ? parsed.filter((t) => Array.isArray(t.messages) && t.messages.length > 0)
        : [];
    } catch {
      return [];
    }
  }

  function saveThreads() {
    try {
      const nonEmpty = threads.filter((t) => t.messages.length > 0).slice(0, 30);
      localStorage.setItem(STORAGE_THREADS, JSON.stringify(nonEmpty));
    } catch {
      // Ignore storage quota errors
    }
  }

  function getActiveThread() {
    return threads.find((t) => t.id === activeThreadId) || null;
  }

  function createThread(title) {
    const thread = {
      id: "t_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6),
      title: title.slice(0, 44),
      messages: [],
    };
    threads.unshift(thread);
    activeThreadId = thread.id;
    renderThreadList();
    return thread;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdown(text) {
    const codeBlocks = [];
    const withPlaceholders = text.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      const safeLang = escapeHtml(lang || "code");
      const safeCode = escapeHtml(code.replace(/\n$/, ""));
      codeBlocks.push(
        `<div class="code-block"><div class="code-header"><span>${safeLang}</span><button type="button" class="copy-btn code-copy-btn">Copy</button></div><pre><code>${safeCode}</code></pre></div>`
      );
      return `\n@@CODEBLOCK_${idx}@@\n`;
    });

    const lines = withPlaceholders.split("\n");
    const htmlParts = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) {
        htmlParts.push("</ul>");
        inUl = false;
      }
      if (inOl) {
        htmlParts.push("</ol>");
        inOl = false;
      }
    };

    const formatInline = (raw) => {
      let s = escapeHtml(raw);
      s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
      s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      return s;
    };

    for (const line of lines) {
      const trimmed = line.trim();
      const cbMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
      if (cbMatch) {
        closeLists();
        htmlParts.push(codeBlocks[Number(cbMatch[1])]);
        continue;
      }
      if (!trimmed) {
        closeLists();
        continue;
      }
      if (/^###\s+/.test(trimmed)) {
        closeLists();
        htmlParts.push(`<h3>${formatInline(trimmed.replace(/^###\s+/, ""))}</h3>`);
      } else if (/^##\s+/.test(trimmed)) {
        closeLists();
        htmlParts.push(`<h2>${formatInline(trimmed.replace(/^##\s+/, ""))}</h2>`);
      } else if (/^#\s+/.test(trimmed)) {
        closeLists();
        htmlParts.push(`<h1>${formatInline(trimmed.replace(/^#\s+/, ""))}</h1>`);
      } else if (/^[-*]\s+/.test(trimmed)) {
        if (inOl) {
          htmlParts.push("</ol>");
          inOl = false;
        }
        if (!inUl) {
          htmlParts.push("<ul>");
          inUl = true;
        }
        htmlParts.push(`<li>${formatInline(trimmed.replace(/^[-*]\s+/, ""))}</li>`);
      } else if (/^\d+\.\s+/.test(trimmed)) {
        if (inUl) {
          htmlParts.push("</ul>");
          inUl = false;
        }
        if (!inOl) {
          htmlParts.push("<ol>");
          inOl = true;
        }
        htmlParts.push(`<li>${formatInline(trimmed.replace(/^\d+\.\s+/, ""))}</li>`);
      } else {
        closeLists();
        htmlParts.push(`<p>${formatInline(line)}</p>`);
      }
    }
    closeLists();
    return htmlParts.join("");
  }

  function renderThreadList() {
    threadList.innerHTML = "";
    const visibleThreads = threads.filter((t) => t.messages.length > 0);
    if (visibleThreads.length === 0) {
      const empty = document.createElement("div");
      empty.style.padding = "8px 10px";
      empty.style.fontSize = "12px";
      empty.style.color = "var(--text-muted)";
      empty.textContent = "No conversations yet";
      threadList.appendChild(empty);
      return;
    }

    visibleThreads.forEach((thread) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "thread-item" + (thread.id === activeThreadId ? " active" : "");

      const titleSpan = document.createElement("span");
      titleSpan.className = "thread-title";
      titleSpan.textContent = thread.title;

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "thread-delete";
      delBtn.textContent = "×";
      delBtn.title = "Delete conversation";
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        threads = threads.filter((t) => t.id !== thread.id);
        if (activeThreadId === thread.id) {
          activeThreadId = null;
        }
        saveThreads();
        renderThreadList();
        renderMessages();
      });

      btn.appendChild(titleSpan);
      btn.appendChild(delBtn);
      btn.addEventListener("click", () => {
        activeThreadId = thread.id;
        renderThreadList();
        renderMessages();
      });
      threadList.appendChild(btn);
    });
  }

  function buildMetaBar(msg) {
    const meta = document.createElement("div");
    meta.className = "msg-meta";

    if (msg.provider) {
      const prov = document.createElement("span");
      prov.className = "meta-badge";
      prov.textContent = `${msg.provider}${msg.model ? " · " + msg.model : ""}`;
      meta.appendChild(prov);
    }

    if (msg.cached) {
      const cached = document.createElement("span");
      cached.className = "meta-badge cached";
      cached.textContent = "⚡ Cached · 0 quota";
      meta.appendChild(cached);
    } else if (typeof msg.latency_s === "number") {
      const lat = document.createElement("span");
      lat.className = "meta-badge";
      lat.textContent = `${msg.latency_s.toFixed(2)}s`;
      meta.appendChild(lat);
    }

    if (Array.isArray(msg.fallback_chain) && msg.fallback_chain.length > 1) {
      const fb = document.createElement("span");
      fb.className = "meta-badge fallback";
      fb.textContent = `Fallback: ${msg.fallback_chain.join(" → ")}`;
      meta.appendChild(fb);
    }

    if (!msg.streaming && msg.content) {
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "copy-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", () => {
        navigator.clipboard?.writeText(msg.content);
        copyBtn.textContent = "Copied";
        setTimeout(() => {
          copyBtn.textContent = "Copy";
        }, 1400);
      });
      meta.appendChild(copyBtn);
    }

    return meta;
  }

  function renderExtractContent(msg) {
    const data = msg.extracted || {};
    const payments = Array.isArray(data.payments) && data.payments.length > 0
      ? data.payments
      : [{ name: data.name ?? null, amount: data.amount ?? null, currency: data.currency ?? null, date: data.date ?? null }];
    const jsonPretty = JSON.stringify(
      payments.length > 1
        ? { payments }
        : { name: payments[0].name ?? null, amount: payments[0].amount ?? null, currency: payments[0].currency ?? null, date: payments[0].date ?? null },
      null,
      2
    );

    const gridsHtml = payments.map((p) => {
      const amountText = p.amount != null ? `${p.amount}${p.currency ? " " + p.currency : ""}` : "—";
      return `
        <div class="extract-grid">
          <div class="extract-field">
            <div class="extract-label">Name</div>
            <div class="extract-value">${escapeHtml(p.name ?? "—")}</div>
          </div>
          <div class="extract-field">
            <div class="extract-label">Amount</div>
            <div class="extract-value">${escapeHtml(amountText)}</div>
          </div>
          <div class="extract-field">
            <div class="extract-label">Date</div>
            <div class="extract-value">${escapeHtml(p.date ?? "—")}</div>
          </div>
        </div>
      `;
    }).join("");

    const card = document.createElement("div");
    card.className = "extract-card";
    card.innerHTML = `
      ${gridsHtml}
      <div class="code-block" style="margin:0;">
        <div class="code-header">
          <span>json</span>
          <button type="button" class="copy-btn code-copy-btn">Copy</button>
        </div>
        <pre><code>${escapeHtml(jsonPretty)}</code></pre>
      </div>
    `;
    return card;
  }

  function renderMessages() {
    const thread = getActiveThread();
    if (!thread || thread.messages.length === 0) {
      welcomeView.classList.remove("hidden");
      messagesContainer.classList.add("hidden");
      messagesContainer.innerHTML = "";
      return;
    }

    welcomeView.classList.add("hidden");
    messagesContainer.classList.remove("hidden");
    messagesContainer.innerHTML = "";

    for (const msg of thread.messages) {
      const row = document.createElement("div");
      row.className = `msg-row ${msg.role}`;

      if (msg.role === "user") {
        const bubble = document.createElement("div");
        bubble.className = "user-bubble";
        bubble.textContent = msg.content;
        row.appendChild(bubble);
      } else {
        const avatar = document.createElement("div");
        avatar.className = "msg-avatar";
        avatar.textContent = "✦";

        const body = document.createElement("div");
        body.className = "assistant-body";

        if (msg.error) {
          const err = document.createElement("div");
          err.className = "error-box";
          err.textContent = msg.error;
          body.appendChild(err);
        } else if (msg.kind === "extract" && msg.extracted) {
          body.appendChild(renderExtractContent(msg));
        } else {
          const prose = document.createElement("div");
          prose.className = "assistant-prose";
          prose.innerHTML = renderMarkdown(msg.content || "");
          if (msg.streaming) {
            const cursor = document.createElement("span");
            cursor.className = "stream-cursor";
            prose.appendChild(cursor);
          }
          body.appendChild(prose);
        }

        if (!msg.error && Array.isArray(msg.citations) && msg.citations.length > 0) {
          const citWrap = document.createElement("div");
          citWrap.className = "citations-list";
          msg.citations.forEach((c) => {
            const item = document.createElement("div");
            item.className = "citation-item";
            item.innerHTML = `<div class="citation-head">${escapeHtml(c.source)} · Page ${escapeHtml(c.page)}</div><div>${escapeHtml(c.quote)}</div>`;
            citWrap.appendChild(item);
          });
          body.appendChild(citWrap);
        }

        if (!msg.error && (msg.provider || msg.cached || msg.kind === "docs")) {
          body.appendChild(buildMetaBar(msg));
        }

        row.appendChild(avatar);
        row.appendChild(body);
      }

      messagesContainer.appendChild(row);
    }

    messagesContainer.querySelectorAll(".code-copy-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const codeEl = btn.closest(".code-block")?.querySelector("code");
        if (codeEl) {
          navigator.clipboard?.writeText(codeEl.textContent || "");
          btn.textContent = "Copied";
          setTimeout(() => {
            btn.textContent = "Copy";
          }, 1400);
        }
      });
    });

    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  function setMode(mode) {
    currentMode = mode;
    modeChatBtn.classList.toggle("active", mode === "chat");
    if (modeDocsBtn) modeDocsBtn.classList.toggle("active", mode === "docs");
    modeExtractBtn.classList.toggle("active", mode === "extract");
    if (mode === "chat") {
      promptInput.placeholder = "Message C3 LLM...";
      modeHint.textContent = "Streams word-by-word";
    } else if (mode === "docs") {
      promptInput.placeholder = "Ask a question about your document...";
      modeHint.textContent = "Hybrid RAG + citations via /answer";
    } else {
      promptInput.placeholder = 'Paste messy text (e.g. "Rahul paid 500 rupees on 3 Dec")...';
      modeHint.textContent = "Extracts name, amount & date";
    }
  }

  function setBusy(busy) {
    sendIcon.classList.toggle("hidden", busy);
    stopIcon.classList.toggle("hidden", !busy);
    sendBtn.title = busy ? "Stop generating" : "Send";
  }

  function startWakeTimer() {
    clearWakeTimer();
    wakeTimer = setTimeout(() => {
      wakeBanner.classList.remove("hidden");
    }, 2200);
  }

  function clearWakeTimer() {
    if (wakeTimer) {
      clearTimeout(wakeTimer);
      wakeTimer = null;
    }
    wakeBanner.classList.add("hidden");
  }

  async function refreshStatus() {
    try {
      const resp = await fetch(`${API_BASE}/api/status`);
      if (!resp.ok) return;
      const data = await resp.json();
      providerPills.innerHTML = "";
      for (const name of data.order || ["gemini", "groq", "nvidia"]) {
        const info = data.providers?.[name] || {};
        const item = document.createElement("span");
        item.className = "provider-dot-item";
        const dot = document.createElement("i");
        dot.className = "dot";
        if (!info.configured) dot.classList.add("unconfigured");
        else if (info.circuit_open) dot.classList.add("tripped");
        item.appendChild(dot);
        item.appendChild(document.createTextNode(name));
        item.title = info.model || name;
        providerPills.appendChild(item);
      }
      const cache = data.cache || {};
      cacheStatsText.textContent = `Cache: ${cache.entries ?? 0} saved · ${cache.hits ?? 0} hits`;
    } catch {
      // Ignore transient network errors
    }
  }

  async function sendPrompt(rawText) {
    const text = rawText.trim();
    if (!text || abortController) return;

    let thread = getActiveThread();
    if (!thread) {
      thread = createThread(text);
    }

    const priorHistory = thread.messages
      .filter((m) => !m.error && m.kind === currentMode && m.content)
      .slice(-10)
      .map((m) => ({ role: m.role, content: m.content }));

    thread.messages.push({ role: "user", kind: currentMode, content: text });
    const assistantMsg = {
      role: "assistant",
      kind: currentMode,
      content: "",
      streaming: currentMode === "chat",
      provider: null,
      model: null,
      cached: false,
      latency_s: null,
      fallback_chain: [],
      extracted: null,
      error: null,
    };
    thread.messages.push(assistantMsg);
    renderThreadList();
    renderMessages();

    promptInput.value = "";
    promptInput.style.height = "auto";

    abortController = new AbortController();
    setBusy(true);
    startWakeTimer();

    const selectedProvider = providerSelect.value;
    const useCache = useCacheToggle.checked;

    try {
      if (currentMode === "extract") {
        const resp = await fetch(`${API_BASE}/extract`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text,
            provider: selectedProvider,
            use_cache: useCache,
          }),
          signal: abortController.signal,
        });
        clearWakeTimer();
        if (!resp.ok) {
          const errBody = await resp.json().catch(() => ({}));
          throw new Error(errBody.detail || `HTTP ${resp.status}`);
        }
        const data = await resp.json();
        assistantMsg.extracted = {
          name: data.name,
          amount: data.amount,
          currency: data.currency,
          date: data.date,
          payments: data.payments || [],
        };
        assistantMsg.content = JSON.stringify(assistantMsg.extracted, null, 2);
        assistantMsg.provider = data.provider;
        assistantMsg.model = data.model;
        assistantMsg.cached = data.cached;
        assistantMsg.latency_s = data.latency_s;
        assistantMsg.fallback_chain = data.fallback_chain || [];
      } else if (currentMode === "docs") {
        const resp = await fetch(`${API_BASE}/answer`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: text,
            history: priorHistory,
          }),
          signal: abortController.signal,
        });
        clearWakeTimer();
        if (!resp.ok) {
          const errBody = await resp.json().catch(() => ({}));
          throw new Error(errBody.detail || `HTTP ${resp.status}`);
        }
        const data = await resp.json();
        assistantMsg.content = data.answer;
        assistantMsg.citations = data.citations || [];
        assistantMsg.provider = data.found ? "rag" : "gate";
      } else {
        const resp = await fetch(`${API_BASE}/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: text,
            history: priorHistory,
            provider: selectedProvider,
            use_cache: useCache,
            stream: true,
          }),
          signal: abortController.signal,
        });

        if (!resp.ok) {
          const errBody = await resp.json().catch(() => ({}));
          throw new Error(errBody.detail || `HTTP ${resp.status}`);
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let currentEvent = "message";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          clearWakeTimer();

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const rawLine of lines) {
            const line = rawLine.trimEnd();
            if (line.startsWith("event:")) {
              currentEvent = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              const payload = JSON.parse(line.slice(5).trim());
              if (currentEvent === "meta") {
                assistantMsg.provider = payload.provider;
                assistantMsg.model = payload.model;
                assistantMsg.cached = Boolean(payload.cached);
                assistantMsg.fallback_chain = payload.fallback_chain || [];
              } else if (currentEvent === "token") {
                assistantMsg.content += payload.token || "";
                renderMessages();
              } else if (currentEvent === "done") {
                assistantMsg.streaming = false;
                assistantMsg.provider = payload.provider;
                assistantMsg.model = payload.model;
                assistantMsg.cached = Boolean(payload.cached);
                assistantMsg.latency_s = payload.latency_s;
                assistantMsg.fallback_chain = payload.fallback_chain || [];
              } else if (currentEvent === "error") {
                throw new Error(payload.message || "Streaming error");
              }
            }
          }
        }
        assistantMsg.streaming = false;
      }
    } catch (err) {
      clearWakeTimer();
      assistantMsg.streaming = false;
      if (err.name === "AbortError") {
        if (!assistantMsg.content) {
          assistantMsg.content = "_Generation stopped._";
        }
      } else {
        assistantMsg.error = err.message || "Request failed";
      }
    } finally {
      clearWakeTimer();
      abortController = null;
      setBusy(false);
      saveThreads();
      renderThreadList();
      renderMessages();
      refreshStatus();
    }
  }

  collapseSidebarBtn.addEventListener("click", () => {
    appShell.classList.add("sidebar-collapsed");
  });

  openSidebarBtn.addEventListener("click", () => {
    appShell.classList.remove("sidebar-collapsed");
  });

  // Never create an empty chat when already on an empty/new chat view
  newChatBtn.addEventListener("click", () => {
    const active = getActiveThread();
    if (!active || active.messages.length === 0) {
      activeThreadId = null;
      renderMessages();
      promptInput.focus();
      return;
    }
    if (abortController) abortController.abort();
    activeThreadId = null;
    renderThreadList();
    renderMessages();
    promptInput.focus();
  });

  providerSelect.addEventListener("change", () => {
    const val = providerSelect.value;
    routePill.textContent =
      val === "auto"
        ? "Auto · Gemini → Groq → NVIDIA"
        : `Pinned · ${val.toUpperCase()}`;
  });

  modeChatBtn.addEventListener("click", () => setMode("chat"));
  if (modeDocsBtn) modeDocsBtn.addEventListener("click", () => setMode("docs"));
  modeExtractBtn.addEventListener("click", () => setMode("extract"));

  promptInput.addEventListener("input", () => {
    promptInput.style.height = "auto";
    promptInput.style.height = Math.min(promptInput.scrollHeight, 180) + "px";
  });

  promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!abortController) {
        sendPrompt(promptInput.value);
      }
    }
  });

  composerForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if (abortController) {
      abortController.abort();
    } else {
      sendPrompt(promptInput.value);
    }
  });

  document.querySelectorAll(".starter-card").forEach((card) => {
    card.addEventListener("click", () => {
      const mode = card.getAttribute("data-mode") || "chat";
      const prompt = card.getAttribute("data-prompt") || "";
      setMode(mode);
      sendPrompt(prompt);
    });
  });

  refreshStatusBtn.addEventListener("click", refreshStatus);

  clearCacheBtn.addEventListener("click", async () => {
    await fetch(`${API_BASE}/api/cache/clear`, { method: "POST" });
    refreshStatus();
  });

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    themeIcon.textContent = theme === "dark" ? "☀" : "☾";
    themeLabel.textContent = theme === "dark" ? "Light mode" : "Dark mode";
    localStorage.setItem(STORAGE_THEME, theme);
  }

  themeToggleBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(current === "dark" ? "light" : "dark");
  });

  applyTheme(localStorage.getItem(STORAGE_THEME) || "dark");
  setMode("chat");
  renderThreadList();
  renderMessages();
  refreshStatus();
})();
