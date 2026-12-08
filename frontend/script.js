// ------------------------------------------------------------
// API endpoint — the deployed Render server by default; automatically
// switches to your local Flask server when you open the page from localhost.
// (Not shown anywhere in the UI anymore.)
// ------------------------------------------------------------
const PROD_API = "https://fake-news-detector-4h7t.onrender.com/predict";
const LOCAL_API = "http://localhost:5000/predict";
const isLocal = ["localhost", "127.0.0.1", ""].includes(location.hostname);
const API_URL = isLocal ? LOCAL_API : PROD_API;

const SAMPLES = [
  "SHOCKING: Secret government insiders EXPOSED — what they are hiding from you will leave you speechless!!! Share before they delete this!",
  "WASHINGTON — The Senate voted 62-38 on Tuesday to approve a bipartisan infrastructure funding bill, sending the measure to the House, where a vote is expected next week, officials said.",
  "Doctors HATE this one weird trick: scientists confirm a common kitchen spice cures every disease overnight, and big pharma is begging you not to find out.",
];

const $ = (id) => document.getElementById(id);
const articleInput = $("articleInput");
const analyzeBtn = $("analyzeBtn");
const clearBtn = $("clearBtn");
const statusText = $("statusText");
const slip = $("slip");
const verdict = $("verdict");
const ledText = $("ledText");
const needle = $("needle");
const stamp = $("stamp");
const stampText = $("stampText");
const confNum = $("confNum");
const confLab = $("confLab");
const barReal = $("barReal");
const barFake = $("barFake");
const pctReal = $("pctReal");
const pctFake = $("pctFake");
const flags = $("flags");
const flagList = $("flagList");
const historySection = $("historySection");
const historyList = $("historyList");
const countEl = $("count");

let history = [];
let wakeTimer = null;

// --- gauge ticks -------------------------------------------------
(function buildTicks() {
  const g = $("ticks");
  const NS = "http://www.w3.org/2000/svg";
  for (let i = 0; i <= 20; i++) {
    const a = Math.PI - (i / 20) * Math.PI;
    const major = i % 5 === 0;
    const r1 = major ? 98 : 104;
    const r2 = 112;
    const l = document.createElementNS(NS, "line");
    l.setAttribute("x1", 150 + r1 * Math.cos(a));
    l.setAttribute("y1", 150 - r1 * Math.sin(a));
    l.setAttribute("x2", 150 + r2 * Math.cos(a));
    l.setAttribute("y2", 150 - r2 * Math.sin(a));
    if (major) l.setAttribute("class", "major");
    g.appendChild(l);
  }
})();

$("caseNo").textContent = "#" + String(Math.floor(Math.random() * 9000) + 1000);

// --- input helpers ------------------------------------------------
articleInput.addEventListener("input", () => {
  countEl.textContent = articleInput.value.length.toLocaleString() + " chars";
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    articleInput.value = SAMPLES[Number(chip.dataset.sample)];
    articleInput.dispatchEvent(new Event("input"));
    articleInput.focus();
  });
});

clearBtn.addEventListener("click", () => {
  articleInput.value = "";
  articleInput.dispatchEvent(new Event("input"));
  setStatus("");
  resetVerdict();
  articleInput.focus();
});

articleInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") analyzeBtn.click();
});

function setStatus(msg, info = false) {
  statusText.textContent = msg;
  statusText.classList.toggle("info", info);
}

// --- verdict states -----------------------------------------------
function setNeedle(fakeProb) {
  needle.style.animation = "none";
  needle.style.transform = `rotate(${(fakeProb - 0.5) * 168}deg)`;
}

function resetVerdict() {
  verdict.dataset.state = "idle";
  ledText.textContent = "STANDBY";
  needle.style.animation = "";
  needle.style.transform = "";
  stamp.classList.remove("slam");
  stampText.textContent = "AWAITING EVIDENCE";
  confNum.textContent = "--";
  confLab.textContent = "confidence";
  barReal.style.width = barFake.style.width = "0%";
  pctReal.textContent = pctFake.textContent = "--";
  flags.classList.add("hidden");
}

function startLoading() {
  verdict.dataset.state = "loading";
  ledText.textContent = "SCANNING";
  needle.style.animation = "";
  needle.style.transform = "";
  stamp.classList.remove("slam");
  stampText.textContent = "ANALYZING…";
  confNum.textContent = "··";
  barReal.style.width = barFake.style.width = "0%";
  pctReal.textContent = pctFake.textContent = "--";
  flags.classList.add("hidden");
  slip.classList.add("scanning");
  wakeTimer = setTimeout(
    () => setStatus("Server is waking up (free hosting) — first scan can take ~30s…", true),
    5000
  );
}

function stopLoading() {
  clearTimeout(wakeTimer);
  slip.classList.remove("scanning");
}

// --- main action ----------------------------------------------------
analyzeBtn.addEventListener("click", async () => {
  const text = articleInput.value.trim();
  if (!text) {
    setStatus("The slip is empty — paste something first.");
    articleInput.focus();
    return;
  }

  analyzeBtn.disabled = true;
  analyzeBtn.querySelector(".go-label").textContent = "Scanning";
  setStatus("");
  startLoading();

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json();

    if (!response.ok) {
      resetVerdict();
      setStatus(data.error || "Something went wrong.");
      return;
    }
    renderResult(data, text);
    setStatus("");
  } catch (err) {
    resetVerdict();
    setStatus("Couldn't reach the lie detector. Check your connection and try again.");
    console.error(err);
  } finally {
    stopLoading();
    analyzeBtn.disabled = false;
    analyzeBtn.querySelector(".go-label").textContent = "Run the test";
  }
});

const COPY = {
  REAL: { stamp: "Likely Real", led: "VERIFIED-ISH", state: "real" },
  FAKE: { stamp: "Likely Fake", led: "ALARM", state: "fake" },
  UNCERTAIN: { stamp: "Can't Tell", led: "INCONCLUSIVE", state: "uncertain" },
};

function renderResult(data, originalText) {
  const label = String(data.label || "UNCERTAIN").toUpperCase();
  const c = COPY[label] || COPY.UNCERTAIN;

  const realProb = (data.probabilities?.REAL ?? 0) * 100;
  const fakeProb = (data.probabilities?.FAKE ?? 0) * 100;

  verdict.dataset.state = c.state;
  ledText.textContent = c.led;
  stampText.textContent = c.stamp;
  confLab.textContent =
    label === "UNCERTAIN" && data.leaning ? `confidence · leaning ${String(data.leaning).toLowerCase()}` : "confidence";

  // restart stamp + shake animations
  stamp.classList.remove("slam");
  verdict.classList.remove("shake");
  void stamp.offsetWidth;
  stamp.classList.add("slam");
  if (c.state === "fake") verdict.classList.add("shake");

  setNeedle(fakeProb / 100);
  countUp(confNum, (data.confidence ?? 0) * 100, 1100);

  barReal.style.width = realProb + "%";
  barFake.style.width = fakeProb + "%";
  pctReal.textContent = realProb.toFixed(1) + "%";
  pctFake.textContent = fakeProb.toFixed(1) + "%";

  flagList.innerHTML = "";
  (data.warnings || []).forEach((w) => {
    const li = document.createElement("li");
    li.textContent = w; // textContent: never trust server strings as HTML
    flagList.appendChild(li);
  });
  flags.classList.toggle("hidden", !(data.warnings && data.warnings.length));

  addToHistory(originalText, label, data.confidence ?? 0);
  if (window.matchMedia("(max-width: 900px)").matches) {
    verdict.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function countUp(el, target, ms) {
  const start = performance.now();
  function frame(now) {
    const t = Math.min(1, (now - start) / ms);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = (target * eased).toFixed(1);
    if (t < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

// --- history -------------------------------------------------------
const COLORS = { REAL: "var(--mint)", FAKE: "var(--ember)", UNCERTAIN: "var(--amber)" };

function addToHistory(text, label, confidence) {
  history.unshift({ text, label, confidence });
  history = history.slice(0, 5);

  historyList.innerHTML = "";
  history.forEach((item, i) => {
    const li = document.createElement("li");
    li.className = "file";
    li.style.setProperty("--c", COLORS[item.label] || COLORS.UNCERTAIN);
    li.style.animationDelay = i * 0.05 + "s";

    const tag = document.createElement("div");
    tag.className = "tag";
    tag.textContent = `${item.label} · ${(item.confidence * 100).toFixed(0)}%`;

    const snip = document.createElement("p");
    snip.className = "snip";
    snip.textContent = item.text;

    li.append(tag, snip);
    historyList.appendChild(li);
  });
  historySection.classList.remove("hidden");
}
