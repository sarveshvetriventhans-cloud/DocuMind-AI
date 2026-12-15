/**
 * DocuMind AI - Main Application State, Health Check, Theme & Modals
 */
(function (global) {
  "use strict";

  const THEME_STORAGE_KEY = "documind_theme";

  function createApp() {
    const state = {
      documents: [],
      chatHistory: [],
      suggestedQuestions: [],
      selectedDocIds: new Set(),
      limits: {
        max_file_size_mb: 10,
        max_question_length: 2000,
      },
      isBusy: false,
    };

    const sidebar = document.getElementById("sidebar");
    const sidebarBackdrop = document.getElementById("sidebar-backdrop");
    const openSidebarBtn = document.getElementById("open-sidebar-btn");
    const closeSidebarBtn = document.getElementById("close-sidebar-btn");

    const scopeBanner = document.getElementById("scope-banner");
    const scopeBannerText = document.getElementById("scope-banner-text");
    const resetScopeBtn = document.getElementById("reset-scope-btn");
    const uploadLimitLabel = document.getElementById("upload-limit-label");

    const apiStatusPill = document.getElementById("api-status-pill");
    const apiStatusText = document.getElementById("api-status-text");

    const themeToggleBtn = document.getElementById("theme-toggle-btn");
    const themeIconSun = document.getElementById("theme-icon-sun");
    const themeIconMoon = document.getElementById("theme-icon-moon");
    const toastContainer = document.getElementById("toast-container");

    function showToast(message, type = "info") {
      const toast = document.createElement("div");
      toast.className = `toast ${type}`;
      toast.textContent = message;
      toastContainer.appendChild(toast);
      setTimeout(() => {
        toast.remove();
      }, 4500);
    }

    function openMobileSidebar() {
      sidebar.classList.add("open");
      sidebarBackdrop.classList.add("open");
    }

    function closeMobileSidebar() {
      sidebar.classList.remove("open");
      sidebarBackdrop.classList.remove("open");
    }

    function applyTheme(theme) {
      const resolved = theme === "light" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", resolved);
      localStorage.setItem(THEME_STORAGE_KEY, resolved);
      themeIconSun.classList.toggle("hidden", resolved === "dark");
      themeIconMoon.classList.toggle("hidden", resolved === "light");
    }

    function renderScopeBanner() {
      if (state.selectedDocIds.size === 0) {
        scopeBanner.classList.add("hidden");
        return;
      }
      const selectedNames = state.documents
        .filter((d) => state.selectedDocIds.has(d.document_id))
        .map((d) => d.filename);
      if (selectedNames.length === 0) {
        state.selectedDocIds.clear();
        scopeBanner.classList.add("hidden");
        return;
      }
      scopeBannerText.textContent = `Scoped to: ${selectedNames.join(", ")}`;
      scopeBanner.classList.remove("hidden");
    }

    const app = {
      state,
      showToast,
      closeMobileSidebar,
      setBusy(busy) {
        state.isBusy = Boolean(busy);
        app.upload.renderDocumentList();
        app.chat.updateComposerState();
      },
      toggleDocumentScope(documentId) {
        if (state.selectedDocIds.has(documentId)) {
          state.selectedDocIds.delete(documentId);
        } else {
          state.selectedDocIds.add(documentId);
        }
        renderScopeBanner();
        app.upload.renderDocumentList();
      },
      syncAllViews() {
        renderScopeBanner();
        app.upload.renderDocumentList();
        app.chat.renderChat();
      },
    };

    app.upload = global.DocuMindUpload.initUploadController(app);
    app.chat = global.DocuMindChat.initChatController(app);

    // Modal closing handlers
    document.querySelectorAll("[data-close-modal]").forEach((el) => {
      el.addEventListener("click", () => {
        const modalId = el.getAttribute("data-close-modal");
        const modal = document.getElementById(modalId);
        if (modal) modal.classList.add("hidden");
      });
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        document.querySelectorAll(".modal").forEach((m) => m.classList.add("hidden"));
        closeMobileSidebar();
      }
    });

    openSidebarBtn.addEventListener("click", openMobileSidebar);
    closeSidebarBtn.addEventListener("click", closeMobileSidebar);
    sidebarBackdrop.addEventListener("click", closeMobileSidebar);

    resetScopeBtn.addEventListener("click", () => {
      state.selectedDocIds.clear();
      renderScopeBanner();
      app.upload.renderDocumentList();
    });

    themeToggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "light" ? "dark" : "light");
    });

    async function bootstrap() {
      applyTheme(localStorage.getItem(THEME_STORAGE_KEY) || "dark");

      try {
        const healthRes = await fetch("/api/health", { credentials: "same-origin" });
        if (healthRes.ok) {
          const health = await healthRes.json();
          if (health.limits) {
            state.limits = health.limits;
            uploadLimitLabel.textContent = `Max ${health.limits.max_file_size_mb} MB`;
          }
          if (health.gemini_configured) {
            apiStatusPill.className = "status-pill ready";
            apiStatusText.textContent = `${health.models?.chat || "Gemini"} Ready`;
          } else {
            apiStatusPill.className = "status-pill warn";
            apiStatusText.textContent = "API Key Needed";
            showToast(
              "GEMINI_API_KEY is not configured in .env. Set a valid key to index and query PDFs.",
              "info"
            );
          }
        }
      } catch (_err) {
        apiStatusPill.className = "status-pill warn";
        apiStatusText.textContent = "Offline";
      }

      try {
        const sessionRes = await fetch("/api/session", { credentials: "same-origin" });
        if (sessionRes.ok) {
          const sessionData = await sessionRes.json();
          state.documents = sessionData.documents || [];
          state.chatHistory = sessionData.chat_history || [];
          state.suggestedQuestions = sessionData.suggested_questions || [];
          app.syncAllViews();
        }
      } catch (_err) {
        showToast("Could not restore session state.", "error");
      }
    }

    bootstrap();
    return app;
  }

  document.addEventListener("DOMContentLoaded", createApp);
})(window);
