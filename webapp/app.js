/**
 * SAM VOICE IDENTITY ENGINE — FRONTEND CONTROLLER
 */

document.addEventListener("DOMContentLoaded", () => {
  // --- DOM Elements ---
  const serverDot = document.getElementById("server-dot");
  const serverStatus = document.getElementById("server-status");
  const engineDot = document.getElementById("engine-dot");
  const engineStatus = document.getElementById("engine-status");
  const micDot = document.getElementById("mic-dot");
  const micStatus = document.getElementById("mic-status");

  const btnStart = document.getElementById("btn-start");
  const btnStop = document.getElementById("btn-stop");
  const btnClear = document.getElementById("btn-clear");
  const chkAutoscroll = document.getElementById("chk-autoscroll");
  const transcriptFeed = document.getElementById("transcript-feed");
  const emptyPlaceholder = document.getElementById("empty-placeholder");
  const liveIndicator = document.getElementById("live-indicator");

  const statTotal = document.getElementById("stat-total-turns");
  const statMatched = document.getElementById("stat-matched-turns");
  const statUnknown = document.getElementById("stat-unknown-turns");

  const speakerCountTab = document.getElementById("speaker-count-tab");
  const dbCount = document.getElementById("db-count");
  const dbSize = document.getElementById("db-size");
  const dbModified = document.getElementById("db-modified");
  const speakerListContainer = document.getElementById("speaker-list-container");
  const btnRefreshSpeakers = document.getElementById("btn-refresh-speakers");
  const btnExportDb = document.getElementById("btn-export-db");
  const fileImportDb = document.getElementById("file-import-db");

  const enrollmentForm = document.getElementById("enrollment-form");
  const enrollNameInput = document.getElementById("enroll-name");
  const enrollConsent = document.getElementById("enroll-consent");
  const btnStartEnroll = document.getElementById("btn-start-enroll");
  const enrollmentStepper = document.getElementById("enrollment-stepper");
  const enrollmentStatusText = document.getElementById("enrollment-status-text");
  const enrollmentResult = document.getElementById("enrollment-result");

  const modal = document.getElementById("app-modal");
  const modalTitle = document.getElementById("modal-title");
  const modalBody = document.getElementById("modal-body");
  const modalBtnCancel = document.getElementById("modal-btn-cancel");
  const modalBtnConfirm = document.getElementById("modal-btn-confirm");

  // --- Internal State ---
  let sseSource = null;
  let totalTurns = 0;
  let matchedTurns = 0;
  let unknownTurns = 0;
  let modalConfirmCallback = null;

  // --- Utility: Escape HTML ---
  function escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  // --- Modal Helpers ---
  function showModal(title, message, onConfirm, isDanger = true) {
    modalTitle.textContent = title;
    modalBody.textContent = message;
    modalBtnConfirm.className = isDanger ? "btn btn-danger" : "btn btn-primary";
    modalConfirmCallback = onConfirm;
    modal.style.display = "flex";
  }

  function hideModal() {
    modal.style.display = "none";
    modalConfirmCallback = null;
  }

  modalBtnCancel.addEventListener("click", hideModal);
  modalBtnConfirm.addEventListener("click", () => {
    if (modalConfirmCallback) modalConfirmCallback();
    hideModal();
  });

  // --- Tab Navigation ---
  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      const targetId = tab.getAttribute("data-tab");
      document.getElementById(targetId).classList.add("active");

      if (targetId === "database-tab") {
        fetchSpeakers();
      }
    });
  });

  // --- Status Updates ---
  function updateEngineStatus(state, micActive) {
    engineStatus.textContent = state.charAt(0).toUpperCase() + state.slice(1);
    engineDot.className = "dot";

    if (state === "listening") {
      engineDot.classList.add("listening");
      btnStart.disabled = true;
      btnStop.disabled = false;
      liveIndicator.textContent = "Listening Live";
      liveIndicator.className = "badge text-success";
    } else if (state === "enrolling") {
      engineDot.classList.add("enrolling");
      btnStart.disabled = true;
      btnStop.disabled = true;
      liveIndicator.textContent = "Enrollment Active";
      liveIndicator.className = "badge text-warning";
    } else if (state === "starting" || state === "stopping") {
      engineDot.classList.add("warning");
      btnStart.disabled = true;
      btnStop.disabled = true;
      liveIndicator.textContent = state === "starting" ? "Loading Models..." : "Stopping...";
      liveIndicator.className = "badge text-warning";
    } else if (state === "error") {
      engineDot.classList.add("error");
      btnStart.disabled = false;
      btnStop.disabled = true;
      liveIndicator.textContent = "Engine Error";
      liveIndicator.className = "badge text-danger";
    } else {
      // Idle
      btnStart.disabled = false;
      btnStop.disabled = true;
      liveIndicator.textContent = "Streaming Inactive";
      liveIndicator.className = "badge";
    }

    // Mic status
    micStatus.textContent = micActive ? "Open (16 kHz)" : "Off";
    micDot.className = "dot " + (micActive ? "listening" : "");
  }

  // --- Transcript Rendering ---
  function appendTranscript(entry) {
    if (emptyPlaceholder) {
      emptyPlaceholder.style.display = "none";
    }

    totalTurns++;
    if (entry.is_match) {
      matchedTurns++;
    } else {
      unknownTurns++;
    }

    statTotal.textContent = totalTurns;
    statMatched.textContent = matchedTurns;
    statUnknown.textContent = unknownTurns;

    const isUnknown = !entry.is_match || entry.speaker.toUpperCase() === "UNKNOWN";

    const card = document.createElement("div");
    card.className = "transcript-entry " + (isUnknown ? "unknown-speaker" : "");

    const simText = entry.similarity !== undefined ? `score: ${entry.similarity > 0 ? "+" : ""}${entry.similarity.toFixed(4)}` : "";

    card.innerHTML = `
      <div class="transcript-header">
        <span class="timestamp-badge">[${escapeHtml(entry.start_str)} - ${escapeHtml(entry.end_str)}]</span>
        <span class="speaker-badge ${isUnknown ? "unknown" : "known"}">
          ${isUnknown ? "⚠️ UNKNOWN" : "👤 " + escapeHtml(entry.speaker)}
        </span>
        <span class="similarity-score">${escapeHtml(simText)}</span>
      </div>
      <div class="transcript-text">${escapeHtml(entry.text)}</div>
    `;

    transcriptFeed.appendChild(card);

    if (chkAutoscroll.checked) {
      transcriptFeed.scrollTop = transcriptFeed.scrollHeight;
    }
  }

  // --- Controls: Start, Stop, Clear ---
  btnStart.addEventListener("click", async () => {
    btnStart.disabled = true;
    try {
      const res = await fetch("/api/conversation/start", { method: "POST" });
      const data = await res.json();
      if (data.error) {
        alert("Failed to start conversation: " + data.error);
        btnStart.disabled = false;
      }
    } catch (err) {
      alert("Error starting conversation: " + err.message);
      btnStart.disabled = false;
    }
  });

  btnStop.addEventListener("click", async () => {
    btnStop.disabled = true;
    try {
      await fetch("/api/conversation/stop", { method: "POST" });
    } catch (err) {
      alert("Error stopping conversation: " + err.message);
    }
  });

  btnClear.addEventListener("click", async () => {
    transcriptFeed.innerHTML = "";
    if (emptyPlaceholder) {
      emptyPlaceholder.style.display = "flex";
      transcriptFeed.appendChild(emptyPlaceholder);
    }
    totalTurns = 0;
    matchedTurns = 0;
    unknownTurns = 0;
    statTotal.textContent = "0";
    statMatched.textContent = "0";
    statUnknown.textContent = "0";
    try {
      await fetch("/api/history/clear", { method: "POST" });
    } catch (e) {}
  });

  // --- Speaker Database Operations ---
  async function fetchSpeakers() {
    try {
      const res = await fetch("/api/speakers");
      const data = await res.json();

      if (data.database) {
        dbCount.textContent = data.database.speaker_count || "0";
        dbSize.textContent = (data.database.file_size_bytes || 0).toLocaleString() + " bytes";
        dbModified.textContent = data.database.last_modified || "-";
        speakerCountTab.textContent = data.database.speaker_count || "0";
      }

      speakerListContainer.innerHTML = "";

      if (!data.speakers || data.speakers.length === 0) {
        speakerListContainer.innerHTML = `
          <div class="text-muted" style="padding: 20px; text-align: center;">
            No human speakers currently enrolled.<br>
            Use the <strong>Enroll Speaker</strong> tab to add one.
          </div>
        `;
        return;
      }

      data.speakers.forEach((spk) => {
        const item = document.createElement("div");
        item.className = "speaker-item";
        item.innerHTML = `
          <div class="speaker-item-info">
            <strong>👤 ${escapeHtml(spk.name)}</strong>
            <small>Embedding: ${spk.dimension}-D vector | L2 Norm: ${spk.norm.toFixed(3)}</small>
          </div>
          <button class="btn btn-xs btn-danger btn-delete-spk" data-name="${escapeHtml(spk.name)}">
            Delete
          </button>
        `;

        item.querySelector(".btn-delete-spk").addEventListener("click", () => {
          showModal(
            "Delete Speaker Profile",
            `Are you sure you want to delete '${spk.name}'? An automatic safety backup of the database will be created before deletion.`,
            async () => {
              try {
                const delRes = await fetch("/api/speakers/delete", {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({ name: spk.name }),
                });
                const delData = await delRes.json();
                if (delData.success) {
                  fetchSpeakers();
                } else {
                  alert("Delete failed: " + (delData.error || "Unknown error"));
                }
              } catch (e) {
                alert("Error deleting speaker: " + e.message);
              }
            }
          );
        });

        speakerListContainer.appendChild(item);
      });
    } catch (err) {
      speakerListContainer.innerHTML = `<div class="text-danger">Failed to load speakers: ${escapeHtml(err.message)}</div>`;
    }
  }

  btnRefreshSpeakers.addEventListener("click", fetchSpeakers);

  // Backup Export
  btnExportDb.addEventListener("click", () => {
    window.location.href = "/api/database/export";
  });

  // Backup Import
  fileImportDb.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    showModal(
      "Import Speaker Backup (NPZ)",
      `Importing '${file.name}' will replace or update the human profile database. An automatic safety backup will be created first. Proceed?`,
      async () => {
        const formData = new FormData();
        formData.append("backup_file", file);

        try {
          const res = await fetch("/api/database/import", {
            method: "POST",
            body: formData,
          });
          const data = await res.json();
          if (data.success) {
            alert(`Backup successfully imported! ${data.imported_count} speakers loaded.`);
            fetchSpeakers();
          } else {
            alert("Backup import failed: " + (data.error || "Validation error"));
          }
        } catch (err) {
          alert("Import error: " + err.message);
        } finally {
          fileImportDb.value = "";
        }
      },
      false
    );
  });

  // --- Enrollment Workflow ---
  enrollmentForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = enrollNameInput.value.trim();
    if (!name) return;

    if (!enrollConsent.checked) {
      alert("Speaker consent must be confirmed before enrolling biometric voice data.");
      return;
    }

    enrollmentResult.style.display = "none";
    enrollmentStepper.style.display = "flex";
    btnStartEnroll.disabled = true;

    // Reset step indicators
    for (let i = 1; i <= 3; i++) {
      const stepEl = document.getElementById("stage-" + i);
      stepEl.className = "stage-step";
      stepEl.querySelector(".step-state").textContent = "Waiting";
    }

    try {
      const res = await fetch("/api/enroll", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name, overwrite: false }),
      });
      const data = await res.json();

      if (data.status === "conflict") {
        showModal(
          "Speaker Already Exists",
          `A profile named '${name}' already exists. Do you want to overwrite it with new voice recordings?`,
          async () => {
            await fetch("/api/enroll", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ name: name, overwrite: true }),
            });
          }
        );
        btnStartEnroll.disabled = false;
        enrollmentStepper.style.display = "none";
      } else if (data.error) {
        alert("Failed to start enrollment: " + data.error);
        btnStartEnroll.disabled = false;
        enrollmentStepper.style.display = "none";
      }
    } catch (err) {
      alert("Enrollment error: " + err.message);
      btnStartEnroll.disabled = false;
      enrollmentStepper.style.display = "none";
    }
  });

  function handleEnrollmentStatus(info) {
    if (!info) return;

    enrollmentStatusText.textContent = info.message || "Enrolling...";

    const currentStep = info.step || 1;
    for (let i = 1; i <= 3; i++) {
      const stepEl = document.getElementById("stage-" + i);
      if (i < currentStep) {
        stepEl.className = "stage-step completed";
        stepEl.querySelector(".step-state").textContent = "Accepted ✅";
      } else if (i === currentStep) {
        stepEl.className = "stage-step active";
        stepEl.querySelector(".step-state").textContent = info.status === "recording" ? "Recording 🎤" : "Processing ⚙️";
      } else {
        stepEl.className = "stage-step";
        stepEl.querySelector(".step-state").textContent = "Waiting";
      }
    }

    if (info.status === "success") {
      for (let i = 1; i <= 3; i++) {
        const stepEl = document.getElementById("stage-" + i);
        stepEl.className = "stage-step completed";
        stepEl.querySelector(".step-state").textContent = "Accepted ✅";
      }
      enrollmentResult.className = "enrollment-result text-success";
      enrollmentResult.style.display = "block";
      enrollmentResult.innerHTML = `
        <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid #10b981; padding: 16px; border-radius: 10px; margin-top: 16px;">
          <h4>🎉 Enrollment Complete!</h4>
          <p>${escapeHtml(info.message)}</p>
          <small>Average pairwise consistency: <strong>${info.pairwise_similarity ? info.pairwise_similarity.toFixed(4) : "N/A"}</strong></small>
        </div>
      `;
      btnStartEnroll.disabled = false;
      enrollNameInput.value = "";
      enrollConsent.checked = false;
      fetchSpeakers();
    } else if (info.status === "error") {
      enrollmentResult.className = "enrollment-result text-danger";
      enrollmentResult.style.display = "block";
      enrollmentResult.innerHTML = `
        <div style="background: rgba(239, 68, 68, 0.12); border: 1px solid #ef4444; padding: 16px; border-radius: 10px; margin-top: 16px;">
          <h4>❌ Enrollment Failed</h4>
          <p>${escapeHtml(info.message)}</p>
        </div>
      `;
      btnStartEnroll.disabled = false;
    }
  }

  // --- Server-Sent Events (SSE) Connection ---
  function connectSSE() {
    if (sseSource) {
      sseSource.close();
    }

    sseSource = new EventSource("/api/conversation/events");

    sseSource.onopen = () => {
      serverDot.className = "dot connected";
      serverStatus.textContent = "Connected";
    };

    sseSource.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "connected" && msg.status) {
          updateEngineStatus(msg.status.state, msg.status.mic_active);
          if (msg.status.enrolled_speakers) {
            speakerCountTab.textContent = msg.status.enrolled_speakers.length;
          }
        } else if (msg.type === "status_changed") {
          updateEngineStatus(msg.data.state, msg.data.state === "listening");
        } else if (msg.type === "transcript") {
          appendTranscript(msg.data);
        } else if (msg.type === "enrollment_status") {
          handleEnrollmentStatus(msg.data);
        } else if (msg.type === "speakers_updated") {
          fetchSpeakers();
        } else if (msg.type === "error") {
          alert("Engine Error: " + msg.data.message);
        }
      } catch (e) {
        console.error("SSE parse error", e);
      }
    };

    sseSource.onerror = () => {
      serverDot.className = "dot error";
      serverStatus.textContent = "Reconnecting...";
      // Browser EventSource automatically attempts reconnection
    };
  }

  // Initial load
  connectSSE();
  fetchSpeakers();
});
