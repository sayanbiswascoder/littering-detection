const grid = document.getElementById("violationsGrid");
const emptyState = document.getElementById("emptyState");
const totalCount = document.getElementById("totalCount");
const latestEvent = document.getElementById("latestEvent");
const connectionStatus = document.getElementById("connectionStatus");
const connectionDetail = document.getElementById("connectionDetail");
const refreshBtn = document.getElementById("refreshBtn");
const modal = document.getElementById("modal");
const modalBackdrop = document.getElementById("modalBackdrop");
const closeModal = document.getElementById("closeModal");
const clipPlayer = document.getElementById("clipPlayer");
const modalTitle = document.getElementById("modalTitle");

let violations = [];

function formatDate(value) {
  if (!value) return "Unknown";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

function clipUrl(violation) {
  if (!violation.clip_path) return "";
  const fileName = violation.clip_path.split(/[/\\]/).pop();
  return `/clips/${encodeURIComponent(fileName)}`;
}

function openModal(title, url) {
  modalTitle.textContent = title;
  clipPlayer.src = url;
  clipPlayer.load();
  modal.classList.remove("hidden");
  clipPlayer.play().catch(() => {});
}

function closeClipModal() {
  clipPlayer.pause();
  clipPlayer.removeAttribute("src");
  clipPlayer.load();
  modal.classList.add("hidden");
}

function render() {
  grid.innerHTML = "";
  totalCount.textContent = String(violations.length);
  emptyState.classList.toggle("hidden", violations.length !== 0);

  if (violations.length > 0) {
    latestEvent.textContent = violations[0].violation_id;
  } else {
    latestEvent.textContent = "None yet";
  }

  for (const violation of violations) {
    const article = document.createElement("article");
    article.className = "card";

    const img = document.createElement("img");
    img.className = "thumb";
    img.alt = `Violation ${violation.violation_id}`;
    img.src = violation.screenshot_b64
      ? `data:image/jpeg;base64,${violation.screenshot_b64}`
      : "data:image/svg+xml;charset=utf-8," + encodeURIComponent(
          `<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720">
             <rect width="100%" height="100%" fill="#09111d"/>
             <text x="50%" y="50%" fill="#94a3b8" font-size="42" text-anchor="middle">No preview</text>
           </svg>`
        );

    const body = document.createElement("div");
    body.className = "card-body";
    body.innerHTML = `
      <h3>${violation.garbage_class} near offender #${violation.person_track_id}</h3>
      <div class="meta">
        <span><strong>Violation:</strong> ${violation.violation_id}</span>
        <span><strong>Timestamp:</strong> ${formatDate(violation.timestamp)}</span>
        <span><strong>Location:</strong> ${violation.location || "Unknown"}</span>
        <span><strong>Speed:</strong> ${violation.throw_speed_px_per_frame ?? "0"} px/frame</span>
      </div>
    `;

    const actions = document.createElement("div");
    actions.className = "actions";

    const playButton = document.createElement("button");
    playButton.className = "primary";
    playButton.type = "button";
    playButton.textContent = "Play clip";
    playButton.disabled = !clipUrl(violation);
    playButton.addEventListener("click", () => {
      const url = clipUrl(violation);
      if (url) openModal(violation.violation_id, url);
    });

    const download = document.createElement("a");
    download.className = "button";
    download.href = clipUrl(violation) || "#";
    download.textContent = "Open clip";
    download.target = "_blank";
    download.rel = "noreferrer";
    download.style.pointerEvents = clipUrl(violation) ? "auto" : "none";
    download.style.opacity = clipUrl(violation) ? "1" : "0.5";

    actions.append(playButton, download);
    body.append(actions);
    article.append(img, body);
    grid.append(article);
  }
}

async function loadViolations() {
  const response = await fetch("/api/violations?limit=100");
  if (!response.ok) {
    throw new Error(`Failed to load violations: ${response.status}`);
  }
  violations = await response.json();
  render();
}

function setConnection(state, detail, online) {
  connectionStatus.textContent = state;
  connectionDetail.textContent = detail;
  document.querySelector(".status-dot").style.background = online ? "#36cfc9" : "#ff5d5d";
}

function connectWs() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${location.host}/ws/violations`);

  socket.addEventListener("open", () => {
    setConnection("Live feed connected", "Waiting for new clips", true);
  });

  socket.addEventListener("message", (event) => {
    const payload = JSON.parse(event.data);
    if (payload.type === "violation_saved" && payload.violation) {
      violations = [payload.violation, ...violations.filter((item) => item.violation_id !== payload.violation.violation_id)];
      render();
    }
  });

  socket.addEventListener("close", () => {
    setConnection("Disconnected", "Retrying live feed", false);
    setTimeout(connectWs, 2000);
  });

  socket.addEventListener("error", () => {
    setConnection("Connection issue", "Live feed will reconnect", false);
  });
}

refreshBtn.addEventListener("click", () => {
  loadViolations().catch((error) => {
    setConnection("Load failed", error.message, false);
  });
});

closeModal.addEventListener("click", closeClipModal);
modalBackdrop.addEventListener("click", closeClipModal);

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    closeClipModal();
  }
});

loadViolations()
  .then(() => setConnection("Connected", "Historical violations loaded", true))
  .catch((error) => setConnection("Load failed", error.message, false));

connectWs();

