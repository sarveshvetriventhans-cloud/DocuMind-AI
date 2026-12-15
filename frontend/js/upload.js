/**
 * DocuMind AI - Document Upload & Session Document List Controller
 */
(function (global) {
  "use strict";

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    const kb = bytes / 1024;
    if (kb < 1024) return `${kb.toFixed(1)} KB`;
    return `${(kb / 1024).toFixed(2)} MB`;
  }

  function createSvgIcon(pathD) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", pathD);
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    svg.appendChild(path);
    return svg;
  }

  function initUploadController(app) {
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");
    const browseBtn = document.getElementById("browse-btn");
    const clearDocsBtn = document.getElementById("clear-docs-btn");
    const documentList = document.getElementById("document-list");
    const emptyDocsState = document.getElementById("empty-docs-state");
    const docCountBadge = document.getElementById("doc-count-badge");
    const summarizeAllBtn = document.getElementById("summarize-all-btn");

    const progressCard = document.getElementById("upload-progress-card");
    const statusText = document.getElementById("upload-status-text");
    const percentText = document.getElementById("upload-percent-text");
    const progressBar = document.getElementById("upload-progress-bar");

    function setProgress(visible, label, percent) {
      if (!visible) {
        progressCard.classList.add("hidden");
        progressBar.style.width = "0%";
        return;
      }
      progressCard.classList.remove("hidden");
      statusText.textContent = label;
      percentText.textContent = `${percent}%`;
      progressBar.style.width = `${percent}%`;
    }

    function renderDocumentList() {
      const docs = app.state.documents;
      docCountBadge.textContent = String(docs.length);
      clearDocsBtn.classList.toggle("hidden", docs.length === 0);
      summarizeAllBtn.disabled = docs.length === 0 || app.state.isBusy;

      documentList.innerHTML = "";
      if (docs.length === 0) {
        documentList.appendChild(emptyDocsState);
        emptyDocsState.classList.remove("hidden");
        return;
      }

      docs.forEach((doc) => {
        const isSelected = app.state.selectedDocIds.has(doc.document_id);
        const card = document.createElement("div");
        card.className = `doc-card${isSelected ? " selected" : ""}`;

        const topRow = document.createElement("div");
        topRow.className = "doc-card-top";

        const titleBtn = document.createElement("button");
        titleBtn.type = "button";
        titleBtn.className = "doc-title-btn";
        titleBtn.textContent = doc.filename;
        titleBtn.title = isSelected
          ? "Click to unfilter this document from search scope"
          : "Click to filter questions to this document";
        titleBtn.addEventListener("click", () => {
          app.toggleDocumentScope(doc.document_id);
        });

        const actions = document.createElement("div");
        actions.className = "doc-card-actions";

        const summarizeBtn = document.createElement("button");
        summarizeBtn.type = "button";
        summarizeBtn.className = "doc-mini-btn";
        summarizeBtn.title = `Summarize ${doc.filename}`;
        summarizeBtn.setAttribute("aria-label", `Summarize ${doc.filename}`);
        summarizeBtn.appendChild(createSvgIcon("M4 6h16M4 12h12M4 18h8"));
        summarizeBtn.addEventListener("click", () => {
          app.chat.summarizeDocuments(doc.document_id, doc.filename);
        });

        const deleteBtn = document.createElement("button");
        deleteBtn.type = "button";
        deleteBtn.className = "doc-mini-btn delete";
        deleteBtn.title = `Remove ${doc.filename}`;
        deleteBtn.setAttribute("aria-label", `Remove ${doc.filename}`);
        deleteBtn.appendChild(
          createSvgIcon("M3 6h18M8 6V4h8v2m-9 0v14a1 1 0 001 1h8a1 1 0 001-1V6")
        );
        deleteBtn.addEventListener("click", () => removeDocument(doc.document_id, doc.filename));

        actions.appendChild(summarizeBtn);
        actions.appendChild(deleteBtn);

        topRow.appendChild(titleBtn);
        topRow.appendChild(actions);

        const metaRow = document.createElement("div");
        metaRow.className = "doc-meta";

        const statusBadge = document.createElement("span");
        statusBadge.className = "doc-status-badge";
        statusBadge.textContent = "Indexed";

        const details = document.createElement("span");
        details.textContent = `${formatBytes(doc.size_bytes)} • ${doc.page_count} pg • ${doc.chunk_count} chunks`;

        metaRow.appendChild(statusBadge);
        metaRow.appendChild(details);

        card.appendChild(topRow);
        card.appendChild(metaRow);
        documentList.appendChild(card);
      });
    }

    function uploadFiles(fileList) {
      const files = Array.from(fileList || []);
      if (files.length === 0) return;

      const maxBytes = (app.state.limits.max_file_size_mb || 10) * 1024 * 1024;
      const validFiles = [];
      for (const file of files) {
        if (!file.name.toLowerCase().endsWith(".pdf")) {
          app.showToast(`Skipped "${file.name}": only PDF files are allowed.`, "error");
          continue;
        }
        if (file.size === 0) {
          app.showToast(`Skipped "${file.name}": file is empty.`, "error");
          continue;
        }
        if (file.size > maxBytes) {
          app.showToast(
            `Skipped "${file.name}": exceeds ${app.state.limits.max_file_size_mb || 10} MB limit.`,
            "error"
          );
          continue;
        }
        validFiles.push(file);
      }

      if (validFiles.length === 0) {
        fileInput.value = "";
        return;
      }

      const formData = new FormData();
      validFiles.forEach((f) => formData.append("files", f));

      app.setBusy(true);
      setProgress(true, `Uploading ${validFiles.length} PDF(s)...`, 10);

      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/documents/upload", true);
      xhr.withCredentials = true;

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
          const pct = Math.min(65, Math.round((event.loaded / event.total) * 65));
          setProgress(true, "Uploading PDF(s)...", pct);
          if (pct >= 65) {
            setProgress(true, "Extracting text & indexing vectors...", 78);
          }
        }
      };

      xhr.upload.onload = () => {
        setProgress(true, "Generating embeddings & indexing FAISS...", 85);
      };

      xhr.onload = () => {
        app.setBusy(false);
        fileInput.value = "";

        let data = {};
        try {
          data = JSON.parse(xhr.responseText || "{}");
        } catch (_err) {
          setProgress(false);
          app.showToast("Unexpected server response while uploading.", "error");
          return;
        }

        if (xhr.status >= 200 && xhr.status < 300) {
          setProgress(true, "Indexed successfully", 100);
          setTimeout(() => setProgress(false), 900);

          app.state.documents = data.documents || [];
          app.state.suggestedQuestions = data.suggested_questions || [];
          app.syncAllViews();

          const uploadedCount = (data.uploaded || []).length;
          if (uploadedCount > 0) {
            app.showToast(
              `Indexed ${uploadedCount} PDF document${uploadedCount > 1 ? "s" : ""} successfully.`,
              "success"
            );
          }
          (data.duplicates || []).forEach((dup) => {
            app.showToast(dup.message || `${dup.filename} already uploaded.`, "info");
          });
          (data.errors || []).forEach((err) => {
            app.showToast(`${err.filename}: ${err.error}`, "error");
          });
        } else {
          setProgress(false);
          app.showToast(data.error || "Failed to process uploaded PDF.", "error");
        }
      };

      xhr.onerror = () => {
        app.setBusy(false);
        fileInput.value = "";
        setProgress(false);
        app.showToast("Network error while uploading PDF.", "error");
      };

      xhr.send(formData);
    }

    async function removeDocument(documentId, filename) {
      if (app.state.isBusy) return;
      try {
        const res = await fetch(`/api/documents/${encodeURIComponent(documentId)}`, {
          method: "DELETE",
          credentials: "same-origin",
        });
        const data = await res.json();
        if (!res.ok) {
          app.showToast(data.error || "Failed to remove document.", "error");
          return;
        }
        app.state.documents = data.documents || [];
        app.state.selectedDocIds.delete(documentId);
        app.state.suggestedQuestions = data.suggested_questions || [];
        app.syncAllViews();
        app.showToast(`Removed "${filename}".`, "info");
      } catch (_err) {
        app.showToast("Network error removing document.", "error");
      }
    }

    async function clearAllDocuments() {
      if (app.state.isBusy || app.state.documents.length === 0) return;
      try {
        const res = await fetch("/api/documents", {
          method: "DELETE",
          credentials: "same-origin",
        });
        const data = await res.json();
        if (!res.ok) {
          app.showToast(data.error || "Failed to clear documents.", "error");
          return;
        }
        app.state.documents = [];
        app.state.selectedDocIds.clear();
        app.state.suggestedQuestions = [];
        app.syncAllViews();
        app.showToast("Cleared all uploaded documents from this session.", "info");
      } catch (_err) {
        app.showToast("Network error clearing documents.", "error");
      }
    }

    browseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });

    dropZone.addEventListener("click", () => {
      fileInput.click();
    });

    dropZone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });

    fileInput.addEventListener("change", (e) => {
      uploadFiles(e.target.files);
    });

    ["dragenter", "dragover"].forEach((evtName) => {
      dropZone.addEventListener(evtName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((evtName) => {
      dropZone.addEventListener(evtName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove("drag-over");
      });
    });

    dropZone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files) {
        uploadFiles(e.dataTransfer.files);
      }
    });

    clearDocsBtn.addEventListener("click", clearAllDocuments);

    return {
      renderDocumentList,
      uploadFiles,
    };
  }

  global.DocuMindUpload = { initUploadController };
})(window);
