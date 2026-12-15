/**
 * DocuMind AI - Chat Interface, Source Citations & Summarization Controller
 */
(function (global) {
  "use strict";

  /**
   * XSS-safe Markdown-to-DOM renderer (supports headings, lists, bold, inline code, paragraphs).
   * Never uses innerHTML on untrusted text.
   */
  function appendInlineFormattedText(parent, text) {
    const tokenPattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
    let lastIndex = 0;
    let match;

    while ((match = tokenPattern.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith("**") && token.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = token.slice(2, -2);
        parent.appendChild(strong);
      } else if (token.startsWith("`") && token.endsWith("`")) {
        const code = document.createElement("code");
        code.textContent = token.slice(1, -1);
        parent.appendChild(code);
      }
      lastIndex = tokenPattern.lastIndex;
    }

    if (lastIndex < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function renderSafeMarkdown(container, markdownText) {
    container.innerHTML = "";
    const lines = String(markdownText || "").replace(/\r\n/g, "\n").split("\n");
    let currentList = null;

    const flushList = () => {
      if (currentList) {
        container.appendChild(currentList);
        currentList = null;
      }
    };

    lines.forEach((rawLine) => {
      const line = rawLine.trimEnd();
      const trimmed = line.trim();

      if (!trimmed) {
        flushList();
        return;
      }

      if (trimmed.startsWith("### ")) {
        flushList();
        const h3 = document.createElement("h3");
        appendInlineFormattedText(h3, trimmed.slice(4));
        container.appendChild(h3);
        return;
      }

      if (trimmed.startsWith("## ")) {
        flushList();
        const h2 = document.createElement("h2");
        appendInlineFormattedText(h2, trimmed.slice(3));
        container.appendChild(h2);
        return;
      }

      if (/^[-*]\s+/.test(trimmed)) {
        if (!currentList || currentList.tagName !== "UL") {
          flushList();
          currentList = document.createElement("ul");
        }
        const li = document.createElement("li");
        appendInlineFormattedText(li, trimmed.replace(/^[-*]\s+/, ""));
        currentList.appendChild(li);
        return;
      }

      if (/^\d+\.\s+/.test(trimmed)) {
        if (!currentList || currentList.tagName !== "OL") {
          flushList();
          currentList = document.createElement("ol");
        }
        const li = document.createElement("li");
        appendInlineFormattedText(li, trimmed.replace(/^\d+\.\s+/, ""));
        currentList.appendChild(li);
        return;
      }

      flushList();
      const p = document.createElement("p");
      appendInlineFormattedText(p, trimmed);
      container.appendChild(p);
    });

    flushList();
  }

  function initChatController(app) {
    const chatScrollArea = document.getElementById("chat-scroll-area");
    const welcomeScreen = document.getElementById("welcome-screen");
    const chatMessages = document.getElementById("chat-messages");
    const typingIndicator = document.getElementById("typing-indicator");
    const chatForm = document.getElementById("chat-form");
    const questionInput = document.getElementById("question-input");
    const sendBtn = document.getElementById("send-btn");
    const charCounter = document.getElementById("char-counter");
    const clearChatBtn = document.getElementById("clear-chat-btn");
    const newChatBtn = document.getElementById("new-chat-btn");
    const summarizeAllBtn = document.getElementById("summarize-all-btn");

    const suggestionsContainer = document.getElementById("suggestions-container");
    const suggestionsList = document.getElementById("suggestions-list");
    const quickSuggestionsBar = document.getElementById("quick-suggestions-bar");

    const sourceModal = document.getElementById("source-modal");
    const sourceModalMeta = document.getElementById("source-modal-meta");
    const sourceModalSnippet = document.getElementById("source-modal-snippet");

    const summaryModal = document.getElementById("summary-modal");
    const summaryModalTitle = document.getElementById("summary-modal-title");
    const summaryModalMeta = document.getElementById("summary-modal-meta");
    const summaryModalBody = document.getElementById("summary-modal-body");
    const copySummaryBtn = document.getElementById("copy-summary-btn");

    let lastSummaryMarkdown = "";

    function scrollToBottom() {
      chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
    }

    function openSourceModal(source) {
      sourceModalMeta.textContent = `${source.document_name} — Page ${source.page} (Similarity: ${(Number(source.score) * 100).toFixed(1)}%)`;
      sourceModalSnippet.textContent = source.snippet || "No excerpt available.";
      sourceModal.classList.remove("hidden");
    }

    function createMessageElement(msg) {
      const isUser = msg.role === "user";
      const row = document.createElement("div");
      row.className = `message-row ${isUser ? "user" : "assistant"}`;

      const avatar = document.createElement("div");
      avatar.className = `avatar ${isUser ? "user-avatar" : "ai-avatar"}`;
      avatar.textContent = isUser ? "YOU" : "AI";

      const card = document.createElement("div");
      card.className = "message-card";

      const header = document.createElement("div");
      header.className = "message-header";

      const author = document.createElement("span");
      author.className = "message-author";
      author.textContent = isUser ? "You" : "DocuMind AI";
      header.appendChild(author);

      if (!isUser) {
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "copy-msg-btn";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(msg.content);
            copyBtn.textContent = "Copied!";
            setTimeout(() => {
              copyBtn.textContent = "Copy";
            }, 1500);
          } catch (_err) {
            app.showToast("Unable to copy to clipboard.", "error");
          }
        });
        header.appendChild(copyBtn);
      }

      const contentEl = document.createElement("div");
      contentEl.className = "message-content";
      if (isUser) {
        const p = document.createElement("p");
        p.textContent = msg.content;
        contentEl.appendChild(p);
      } else {
        renderSafeMarkdown(contentEl, msg.content);
      }

      card.appendChild(header);
      card.appendChild(contentEl);

      if (!isUser && Array.isArray(msg.sources) && msg.sources.length > 0) {
        const sourcesBlock = document.createElement("div");
        sourcesBlock.className = "sources-block";

        const label = document.createElement("div");
        label.className = "sources-label";
        label.textContent = "Source References (click to inspect excerpt)";

        const pills = document.createElement("div");
        pills.className = "sources-pills";

        msg.sources.forEach((src) => {
          const pill = document.createElement("button");
          pill.type = "button";
          pill.className = "source-pill";

          const nameSpan = document.createElement("span");
          nameSpan.textContent = src.document_name;

          const pageSpan = document.createElement("span");
          pageSpan.className = "source-page-tag";
          pageSpan.textContent = `p. ${src.page}`;

          pill.appendChild(nameSpan);
          pill.appendChild(pageSpan);
          pill.addEventListener("click", () => openSourceModal(src));
          pills.appendChild(pill);
        });

        sourcesBlock.appendChild(label);
        sourcesBlock.appendChild(pills);
        card.appendChild(sourcesBlock);
      }

      row.appendChild(avatar);
      row.appendChild(card);
      return row;
    }

    function renderChat() {
      const history = app.state.chatHistory;
      const hasMessages = history.length > 0;

      welcomeScreen.classList.toggle("hidden", hasMessages);
      chatMessages.classList.toggle("hidden", !hasMessages);

      chatMessages.innerHTML = "";
      history.forEach((msg) => {
        chatMessages.appendChild(createMessageElement(msg));
      });

      renderSuggestions();
      updateComposerState();
      scrollToBottom();
    }

    function renderSuggestions() {
      const suggestions = app.state.suggestedQuestions || [];
      const hasDocs = app.state.documents.length > 0;
      const hasMessages = app.state.chatHistory.length > 0;

      suggestionsList.innerHTML = "";
      quickSuggestionsBar.innerHTML = "";

      if (!hasDocs || suggestions.length === 0) {
        suggestionsContainer.classList.add("hidden");
        quickSuggestionsBar.classList.add("hidden");
        return;
      }

      if (!hasMessages) {
        suggestionsContainer.classList.remove("hidden");
        quickSuggestionsBar.classList.add("hidden");
        suggestions.forEach((q) => {
          const chip = document.createElement("button");
          chip.type = "button";
          chip.className = "suggestion-chip";
          chip.textContent = q;
          chip.addEventListener("click", () => submitQuestion(q));
          suggestionsList.appendChild(chip);
        });
      } else {
        suggestionsContainer.classList.add("hidden");
        quickSuggestionsBar.classList.remove("hidden");
        suggestions.slice(0, 3).forEach((q) => {
          const chip = document.createElement("button");
          chip.type = "button";
          chip.className = "suggestion-chip";
          chip.textContent = q;
          chip.addEventListener("click", () => submitQuestion(q));
          quickSuggestionsBar.appendChild(chip);
        });
      }
    }

    function updateComposerState() {
      const maxLen = app.state.limits.max_question_length || 2000;
      const len = questionInput.value.length;
      charCounter.textContent = `${len} / ${maxLen}`;

      const hasDocs = app.state.documents.length > 0;
      questionInput.placeholder = hasDocs
        ? "Ask a question about your uploaded PDFs... (Enter to send, Shift+Enter for new line)"
        : "Upload at least one PDF document to start asking questions...";

      sendBtn.disabled =
        app.state.isBusy || !hasDocs || questionInput.value.trim().length === 0;
    }

    async function submitQuestion(rawQuestion) {
      const question = String(rawQuestion || "").trim();
      if (!question || app.state.isBusy) return;

      if (app.state.documents.length === 0) {
        app.showToast("Please upload at least one PDF first.", "error");
        return;
      }

      app.state.chatHistory.push({ role: "user", content: question, sources: [] });
      questionInput.value = "";
      questionInput.style.height = "auto";
      renderChat();

      app.setBusy(true);
      typingIndicator.classList.remove("hidden");
      scrollToBottom();

      const body = { question };
      if (app.state.selectedDocIds.size > 0) {
        body.document_ids = Array.from(app.state.selectedDocIds);
      }

      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "same-origin",
          body: JSON.stringify(body),
        });
        const data = await res.json();

        if (!res.ok) {
          app.state.chatHistory.pop();
          app.showToast(data.error || "Failed to generate response.", "error");
        } else {
          app.state.chatHistory.push({
            role: "assistant",
            content: data.answer,
            sources: data.sources || [],
          });
        }
      } catch (_err) {
        app.state.chatHistory.pop();
        app.showToast("Network error communicating with DocuMind AI.", "error");
      } finally {
        typingIndicator.classList.add("hidden");
        app.setBusy(false);
        renderChat();
      }
    }

    async function clearConversation() {
      if (app.state.isBusy) return;
      try {
        const res = await fetch("/api/chat/history", {
          method: "DELETE",
          credentials: "same-origin",
        });
        if (!res.ok) {
          app.showToast("Failed to clear conversation history.", "error");
          return;
        }
        app.state.chatHistory = [];
        renderChat();
        app.showToast("Started a fresh conversation.", "info");
      } catch (_err) {
        app.showToast("Network error clearing chat history.", "error");
      }
    }

    async function summarizeDocuments(documentId = null, docName = null) {
      if (app.state.isBusy) return;
      if (app.state.documents.length === 0) {
        app.showToast("Upload a PDF document before generating a summary.", "error");
        return;
      }

      app.setBusy(true);
      summaryModalTitle.textContent = docName
        ? `Summary: ${docName}`
        : "Multi-Document Summary";
      summaryModalMeta.textContent = "Generating structured summary with Gemini...";
      summaryModalBody.innerHTML = "<p>Analyzing document content, please wait...</p>";
      summaryModal.classList.remove("hidden");

      try {
        const res = await fetch("/api/documents/summarize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "same-origin",
          body: JSON.stringify(documentId ? { document_id: documentId } : {}),
        });
        const data = await res.json();
        if (!res.ok) {
          summaryModal.classList.add("hidden");
          app.showToast(data.error || "Failed to generate summary.", "error");
          return;
        }
        const docsList = (data.documents_summarized || []).join(", ");
        summaryModalMeta.textContent = `Sources: ${docsList} (${data.pages_covered || 0} pages analyzed)`;
        lastSummaryMarkdown = data.summary || "";
        renderSafeMarkdown(summaryModalBody, lastSummaryMarkdown);
      } catch (_err) {
        summaryModal.classList.add("hidden");
        app.showToast("Network error while summarizing document.", "error");
      } finally {
        app.setBusy(false);
      }
    }

    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      submitQuestion(questionInput.value);
    });

    questionInput.addEventListener("input", () => {
      questionInput.style.height = "auto";
      questionInput.style.height = `${Math.min(160, questionInput.scrollHeight)}px`;
      updateComposerState();
    });

    questionInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!sendBtn.disabled) {
          submitQuestion(questionInput.value);
        }
      }
    });

    clearChatBtn.addEventListener("click", clearConversation);
    newChatBtn.addEventListener("click", () => {
      clearConversation();
      app.closeMobileSidebar();
    });

    summarizeAllBtn.addEventListener("click", () => {
      summarizeDocuments(null, null);
    });

    copySummaryBtn.addEventListener("click", async () => {
      if (!lastSummaryMarkdown) return;
      try {
        await navigator.clipboard.writeText(lastSummaryMarkdown);
        copySummaryBtn.textContent = "Copied!";
        setTimeout(() => {
          copySummaryBtn.textContent = "Copy Summary";
        }, 1500);
      } catch (_err) {
        app.showToast("Unable to copy summary.", "error");
      }
    });

    return {
      renderChat,
      updateComposerState,
      summarizeDocuments,
    };
  }

  global.DocuMindChat = { initChatController };
})(window);
