// Remo voice assistant, web client.
// Records the mic in the browser, sends 16 kHz PCM to /api/transcribe,
// streams the reply from /api/chat, and speaks it with the browser's voices.

const $ = (id) => document.getElementById(id);
const chatEl = $("chat");
const threadEl = $("thread");
const emptyEl = $("empty");
const statusPill = $("status-pill");
const statusText = $("status-text");
const composer = $("type-form");
const input = $("composer-input");
const sendBtn = $("send-btn");
const micBtn = $("mic-btn");
const orbBtn = $("orb-btn");
const msgTemplate = $("msg-template");

const TARGET_RATE = 16000;
const SILENCE_SECONDS = 1.2;   // auto-stop after this much quiet (once you've spoken)
const MAX_SECONDS = 30;        // hard cap on one recording
const SPEECH_RMS = 0.015;      // loudness that counts as speech
const HANDS_FREE_IDLE_SECONDS = 8; // stop waiting if nobody starts talking
const BARGE_RMS = 0.04;        // louder than normal speech threshold: must be clearly talking
const BARGE_MS = 300;          // ...for this long, to ignore coughs and clicks
const PRE_ROLL_SECONDS = 0.8;  // audio kept from just before the interrupt

const history = [];            // [{role, content}] sent to the server each turn
let state = "idle";            // idle | listening | thinking | speaking
let recorder = null;           // active recording session
let replyAbort = null;         // AbortController for the streaming reply
let turnDone = false;          // a reply (or command answer) just finished
let lastReply = "";            // for "repeat that"
let aiName = "Remo";
let imageModel = null;          // picture-creating model, if the server has one           // replaced by the server's ASSISTANT_NAME

// ---------------------------------------------------------------- settings
const settings = {
  voice: localStorage.getItem("voice") || "",
  rate: parseFloat(localStorage.getItem("rate") || "1.1"),
  autoStop: localStorage.getItem("autoStop") !== "false",
  speak: localStorage.getItem("speak") !== "false",
  handsFree: localStorage.getItem("handsFree") === "true",
  gender: localStorage.getItem("gender") || "female",
  bargeIn: localStorage.getItem("bargeIn") === "true",
};
$("rate").value = settings.rate;
$("rate-out").textContent = settings.rate.toFixed(1) + "×";
$("auto-stop").checked = settings.autoStop;
$("speak-replies").checked = settings.speak;
$("hands-free").checked = settings.handsFree;
$("barge-in").checked = settings.bargeIn;

$("rate").oninput = (e) => {
  settings.rate = parseFloat(e.target.value);
  $("rate-out").textContent = settings.rate.toFixed(1) + "×";
  localStorage.setItem("rate", settings.rate);
};
$("auto-stop").onchange = (e) => { settings.autoStop = e.target.checked; localStorage.setItem("autoStop", settings.autoStop); };
$("speak-replies").onchange = (e) => {
  settings.speak = e.target.checked; localStorage.setItem("speak", settings.speak);
  if (!settings.speak) { stopSpeaking(); if (state === "speaking") setState("idle"); }
};
$("hands-free").onchange = (e) => setHandsFree(e.target.checked);
$("barge-in").onchange = (e) => setBargeIn(e.target.checked, true);
$("voice-select").onchange = (e) => setVoice(e.target.value, true);

// ---------------------------------------------------------------- voices
// Browsers don't say whether a voice is a man or a woman, so we sort them by
// their known names (macOS, Google and Microsoft voices). Novelty voices are hidden.
// Best-sounding first: the order decides which voice "Woman" / "Man" picks.
const FEMALE_VOICES = ["Samantha", "Ava", "Allison", "Susan", "Victoria", "Serena", "Kate", "Karen", "Moira",
  "Tessa", "Fiona", "Veena", "Isha", "Zoe", "Nicky", "Martha", "Catherine", "Shelley", "Sandy", "Flo",
  "Joelle", "Kathy", "Grandma", "Zira", "Aria", "Jenny", "Hazel", "Libby", "Sonia", "Michelle", "Emma"];
const MALE_VOICES = ["Daniel", "Alex", "Tom", "Aaron", "Arthur", "Oliver", "Reed", "Eddy", "Rishi", "Gordon",
  "Lee", "Evan", "Nathan", "Rocko", "David", "Mark", "Guy", "Ryan", "George", "Thomas", "Christopher", "Eric",
  "Andrew", "Brian", "Fred", "Albert", "Ralph", "Junior", "Grandpa"];
const NOVELTY_VOICES = ["Bad News", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Good News", "Jester",
  "Organ", "Superstar", "Trinoids", "Whisper", "Wobble", "Zarvox", "Deranged", "Hysterical", "Pipe Organ"];
const ACCENTS = { "en-US": "American", "en-GB": "British", "en-AU": "Australian", "en-IE": "Irish",
  "en-IN": "Indian", "en-ZA": "South African", "en-CA": "Canadian", "en-NZ": "New Zealand", "en-SC": "Scottish" };

let voiceCatalog = [];   // [{voice, name, gender, accent, rank}]

function describeVoice(v) {
  const name = v.name.replace(/\s*\(.*\)\s*$/, "").replace(/^(Google|Microsoft)\s+/, "")
    .replace(/\s+(Online|Natural|Desktop).*$/i, "").trim();
  const lower = v.name.toLowerCase();
  let gender = "other";
  if (NOVELTY_VOICES.includes(name)) gender = null;
  else if (/\bfemale\b/.test(lower)) gender = "female";
  else if (/\bmale\b/.test(lower)) gender = "male";
  else if (FEMALE_VOICES.includes(name.split(" ")[0])) gender = "female";
  else if (MALE_VOICES.includes(name.split(" ")[0])) gender = "male";
  else if (/^google us english$/i.test(v.name)) gender = "female";
  const list = gender === "male" ? MALE_VOICES : FEMALE_VOICES;
  const idx = list.indexOf(name.split(" ")[0]);
  const quality = /enhanced|premium|natural/i.test(v.name) ? 0 : 1;
  return {
    voice: v,
    name: /^google/i.test(v.name) ? v.name.replace(/^Google\s+/, "Google ") : name,
    gender,
    accent: ACCENTS[v.lang] || v.lang,
    rank: quality * 1000 + (idx === -1 ? 500 : idx) + (v.lang === "en-US" ? 0 : 0.5),
  };
}

function voicesFor(gender) {
  return voiceCatalog.filter((d) => d.gender === gender).sort((a, b) => a.rank - b.rank);
}

function currentVoiceInfo() {
  return voiceCatalog.find((d) => d.voice.name === settings.voice);
}

function loadVoices() {
  const all = speechSynthesis.getVoices().filter((v) => v.lang.startsWith("en"));
  if (!all.length) return;
  voiceCatalog = all.map(describeVoice).filter((d) => d.gender);

  // Sidebar select: every voice, grouped.
  const select = $("voice-select");
  select.innerHTML = "";
  for (const [g, label] of [["female", "Woman"], ["male", "Man"], ["other", "Other"]]) {
    const list = voicesFor(g);
    if (!list.length) continue;
    const group = document.createElement("optgroup");
    group.label = label;
    for (const d of list) {
      const opt = document.createElement("option");
      opt.value = d.voice.name;
      opt.textContent = `${d.name} · ${d.accent}`;
      group.appendChild(opt);
    }
    select.appendChild(group);
  }

  // Men / women available?
  document.querySelectorAll(".segmented [data-gender]").forEach((b) => {
    const has = voicesFor(b.dataset.gender).length > 0;
    b.disabled = !has;
    b.title = has ? "" : `No ${b.textContent.toLowerCase()}'s English voice is installed on this computer`;
  });

  const current = currentVoiceInfo();
  if (current) setVoice(current.voice.name, false);
  else setGender(settings.gender, false);
}

function setGender(gender, preview = true) {
  const list = voicesFor(gender);
  if (!list.length) return;
  settings.gender = gender;
  localStorage.setItem("gender", gender);
  const current = currentVoiceInfo();
  // keep the current voice if it already matches, otherwise take the best one
  const pick = current && current.gender === gender ? current : list[0];
  setVoice(pick.voice.name, preview);
}

function setVoice(voiceName, preview = true) {
  const info = voiceCatalog.find((d) => d.voice.name === voiceName);
  if (!info) return;
  settings.voice = voiceName;
  localStorage.setItem("voice", voiceName);
  if (info.gender === "male" || info.gender === "female") {
    settings.gender = info.gender;
    localStorage.setItem("gender", info.gender);
  }
  $("voice-select").value = voiceName;
  $("voice-menu-label").textContent = info.name;
  $("voice-menu-btn").setAttribute("aria-label", `Voice: ${info.name}, ${info.accent}. Change voice`);
  document.querySelectorAll(".segmented [data-gender]").forEach((b) => {
    b.setAttribute("aria-checked", String(b.dataset.gender === info.gender));
  });
  if (!$("voice-menu").hidden) renderVoiceMenu();
  if (preview) previewVoice();
}

function previewVoice() {
  stopSpeaking();
  const was = settings.speak;
  settings.speak = true;
  speak(`Hi, I'm ${aiName}. This is how I sound.`);
  settings.speak = was;
}

// ---- voice dropdown menu
const menuBtn = $("voice-menu-btn");
const menuEl = $("voice-menu");

function renderVoiceMenu() {
  menuEl.innerHTML = "";
  const groups = settings.gender === "male" ? [["male", "Man"], ["female", "Woman"]] : [["female", "Woman"], ["male", "Man"]];
  for (const [g, label] of groups) {
    const list = voicesFor(g);
    if (!list.length) continue;
    const h = document.createElement("div");
    h.className = "menu-heading";
    h.textContent = `${label}'s voices`;
    h.setAttribute("role", "presentation");
    menuEl.appendChild(h);
    for (const d of list) {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "menu-item";
      item.setAttribute("role", "menuitemradio");
      item.setAttribute("aria-checked", String(d.voice.name === settings.voice));
      item.tabIndex = -1;
      item.dataset.voice = d.voice.name;
      item.innerHTML = `<svg class="tick" aria-hidden="true"><use href="#i-check"/></svg><span class="vname"></span><span class="vaccent"></span>`;
      item.querySelector(".vname").textContent = d.name;
      item.querySelector(".vaccent").textContent = d.accent;
      menuEl.appendChild(item);
    }
  }
  if (!menuEl.children.length) menuEl.innerHTML = '<div class="menu-empty">No English voices found.</div>';
}

function openVoiceMenu(focusFirst = false) {
  renderVoiceMenu();
  menuEl.hidden = false;
  menuBtn.setAttribute("aria-expanded", "true");
  const items = [...menuEl.querySelectorAll(".menu-item")];
  const target = items.find((i) => i.getAttribute("aria-checked") === "true") || items[0];
  if (target) { target.scrollIntoView({ block: "nearest" }); if (focusFirst) target.focus(); }
}

function closeVoiceMenu(returnFocus = false) {
  if (menuEl.hidden) return;
  menuEl.hidden = true;
  menuBtn.setAttribute("aria-expanded", "false");
  if (returnFocus) menuBtn.focus();
}

menuBtn.onclick = () => (menuEl.hidden ? openVoiceMenu(true) : closeVoiceMenu());
menuBtn.addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown") { e.preventDefault(); openVoiceMenu(true); }
});
menuEl.addEventListener("click", (e) => {
  const item = e.target.closest(".menu-item");
  if (!item) return;
  setVoice(item.dataset.voice, true);
  closeVoiceMenu(true);
});
menuEl.addEventListener("keydown", (e) => {
  const items = [...menuEl.querySelectorAll(".menu-item")];
  const i = items.indexOf(document.activeElement);
  if (e.key === "ArrowDown") { e.preventDefault(); items[(i + 1) % items.length].focus(); }
  else if (e.key === "ArrowUp") { e.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
  else if (e.key === "Home") { e.preventDefault(); items[0].focus(); }
  else if (e.key === "End") { e.preventDefault(); items[items.length - 1].focus(); }
  else if (e.key === "Escape" || e.key === "Tab") { e.stopPropagation(); closeVoiceMenu(e.key === "Escape"); }
});
document.addEventListener("click", (e) => {
  if (!e.target.closest(".menu-wrap")) closeVoiceMenu();
});

document.querySelectorAll(".segmented [data-gender]").forEach((b) => {
  b.onclick = () => setGender(b.dataset.gender, true);
});
// arrow keys inside the Woman / Man switch
$("voice-menu-btn").closest(".menubar").querySelector(".segmented").addEventListener("keydown", (e) => {
  if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  e.preventDefault();
  const next = settings.gender === "male" ? "female" : "male";
  setGender(next, true);
  document.querySelector(`.segmented [data-gender="${next}"]`).focus();
});

if ("speechSynthesis" in window) {
  loadVoices();
  speechSynthesis.onvoiceschanged = loadVoices;
}

fetch("/api/info").then((r) => r.json()).then((info) => {
  if (info.name) {
    aiName = info.name;
    document.querySelectorAll(".ai-name, .brand-name").forEach((el) => { el.textContent = aiName; });
    document.title = `${aiName} · Voice Assistant`;
    orbBtn.setAttribute("aria-label", `Talk to ${aiName}`);
  }
  $("fact-model").textContent = info.model;
  $("fact-stt").textContent = `Whisper ${info.whisper.replace(".en", "")}`;
  const seers = [info.vision && "sees images", info.ocr && `reads text with ${info.ocr}`].filter(Boolean);
  $("fact-images").textContent = seers.length ? seers.join(", ") : "Not supported by this model";
  imageModel = info.imagine || null;
  $("fact-draw").textContent = imageModel || "Not installed";
  document.querySelector(".chip[data-draw]").hidden = !imageModel;
}).catch(() => {
  $("fact-model").textContent = "Offline";
  setState("error", "Server offline");
});

// Mobile sidebar
function toggleSidebar(open) {
  $("sidebar").classList.toggle("open", open);
  $("scrim").hidden = !open;
  $("open-sidebar").setAttribute("aria-expanded", String(open));
  if (open) $("close-sidebar").focus();
}
$("open-sidebar").onclick = () => toggleSidebar(true);
$("close-sidebar").onclick = () => toggleSidebar(false);
$("scrim").onclick = () => toggleSidebar(false);

$("new-chat").onclick = () => {
  stopEverything();
  resetConversation();
  toggleSidebar(false);
  input.focus();
};

// ---------------------------------------------------------------- UI state
function setState(next, text) {
  state = next === "error" ? "idle" : next;
  const labels = {
    idle: "Ready",
    listening: "Listening",
    thinking: "Thinking",
    speaking: settings.bargeIn ? "Speaking · talk to interrupt" : "Speaking",
    error: "Error",
  };
  statusPill.dataset.state = next;
  statusPill.classList.toggle("hands-free", settings.handsFree);
  statusText.textContent = text || labels[next];
  const listening = next === "listening";
  composer.classList.toggle("listening", listening);
  orbBtn.classList.toggle("listening", listening);
  const label = listening ? "Stop listening" : `Talk to ${aiName}`;
  micBtn.setAttribute("aria-label", label);
  orbBtn.setAttribute("aria-label", label);
  input.placeholder = listening
    ? (settings.autoStop ? "Listening… I'll stop when you pause" : "Listening… tap stop when you're done")
    : "Type, tap the mic, or add an image";
  updateMonitor();
}

function setLevel(v) {
  composer.style.setProperty("--level", v);
  orbBtn.style.setProperty("--level", v);
}

const timeFmt = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });

function addMessage(role, text = "") {
  emptyEl.hidden = true;
  const node = msgTemplate.content.firstElementChild.cloneNode(true);
  node.classList.add(role);
  if (role === "user") node.querySelector(".avatar use").setAttribute("href", "#i-user");
  node.querySelector(".msg-who").textContent = role === "user" ? "You" : aiName;
  const now = new Date();
  const time = node.querySelector(".msg-time");
  time.dateTime = now.toISOString();
  time.textContent = timeFmt.format(now);
  node.querySelector(".msg-text").textContent = text;
  chatEl.appendChild(node);
  scrollDown();
  return node;
}

function scrollDown() { threadEl.scrollTop = threadEl.scrollHeight; }

// ---------------------------------------------------------------- speaking
const speechQueue = [];          // pieces waiting to be handed to the browser
const liveUtterances = new Set();  // keep references: Chrome can drop "onend" for garbage-collected utterances,
                                   // which used to stall the queue and cut answers off half-way
let speakingNow = false;
let speechGen = 0;                 // bumps on every stop, so late "onend" events from old speech are ignored
let lastCancel = 0;

// Make model output pleasant to listen to: no markdown symbols, no raw URLs.
function cleanForSpeech(text) {
  return text
    .replace(/https?:\/\/\S+/g, " link ")
    .replace(/\*\*|__|[*_#`>~|]+/g, " ")
    .replace(/^\s*[-•]\s+/gm, "")
    .replace(/\s+/g, " ")
    .trim();
}

function speak(text) {
  text = cleanForSpeech(text);
  if (!text || !settings.speak || !("speechSynthesis" in window)) return;
  speechQueue.push(text);
  pumpSpeech();
}

function pumpSpeech() {
  if (!speechQueue.length) {
    if (!liveUtterances.size) finishedSpeaking();
    return;
  }
  // Chrome may silently drop speech queued right after cancel(); wait a beat.
  const wait = 150 - (performance.now() - lastCancel);
  if (wait > 0) { setTimeout(pumpSpeech, wait); return; }

  if (state !== "listening") setState("speaking");
  speakingNow = true;
  const gen = speechGen;
  const voice = speechSynthesis.getVoices().find((v) => v.name === settings.voice);
  // Hand every waiting piece to the browser at once: its own queue plays them
  // back-to-back, without the gap of waiting for each one to finish first.
  while (speechQueue.length) {
    const u = new SpeechSynthesisUtterance(speechQueue.shift());
    if (voice) u.voice = voice;
    u.rate = settings.rate;
    liveUtterances.add(u);
    u.onend = u.onerror = () => {
      liveUtterances.delete(u);
      if (gen === speechGen && !liveUtterances.size && !speechQueue.length) finishedSpeaking();
    };
    speechSynthesis.speak(u);
  }
}

function finishedSpeaking() {
  speakingNow = false;
  if (state === "speaking") setState("idle");
  maybeAutoListen();
}

function stopSpeaking() {
  speechGen++;
  speechQueue.length = 0;
  liveUtterances.clear();
  speakingNow = false;
  if ("speechSynthesis" in window) {
    speechSynthesis.cancel();
    lastCancel = performance.now();
  }
}

// Chrome's online voices stop by themselves after ~15 s of continuous speech.
// A quick pause/resume every 10 s keeps them going (local Mac voices don't need it).
setInterval(() => {
  if (!("speechSynthesis" in window) || !speechSynthesis.speaking || speechSynthesis.paused) return;
  const voice = speechSynthesis.getVoices().find((v) => v.name === settings.voice);
  if (voice && !voice.localService) { speechSynthesis.pause(); speechSynthesis.resume(); }
}, 10000);

// Split streamed text into speakable pieces at sentence ends. Pieces shorter
// than the minimum are joined with the next sentence, so "1." or "Dr." are never
// spoken on their own and the voice doesn't keep restarting.
const FIRST_PIECE_MIN = 30;
const PIECE_MIN = 70;
const SENTENCE_BREAK = /[.!?]+["')\]]?\s+/g;

function takeSpeakable(buffer, isFirst) {
  const pieces = [];
  let start = 0;
  let match;
  SENTENCE_BREAK.lastIndex = 0;
  while ((match = SENTENCE_BREAK.exec(buffer))) {
    const end = match.index + match[0].length;
    const min = isFirst && !pieces.length ? FIRST_PIECE_MIN : PIECE_MIN;
    if (end - start >= min) {
      pieces.push(buffer.slice(start, end));
      start = end;
    }
  }
  return [pieces, buffer.slice(start)];
}

function stopEverything() {
  if (replyAbort) replyAbort.abort();
  stopSpeaking();
  if (recorder) recorder.cancel();
  setLevel(0);
  setState("idle");
}

// ---------------------------------------------------------------- chat

async function ask(userText) {
  userText = userText.trim();
  const images = takePendingImages();
  if (!userText && !images.length) return;
  if (replyAbort) replyAbort.abort();
  stopSpeaking();
  const userNode = addMessage("user", userText);
  if (!images.length && imageModel && wantsPicture(userText)) return createPicture(userText);
  const turn = { role: "user", content: userText || "What's in this image?" };
  if (images.length) {
    turn.images = images.map((im) => im.b64);
    showImages(userNode, images);
    if (!userText) userNode.querySelector(".msg-text").hidden = true;
  }

  // A link in the message? Read the page first, then ask about it.
  const url = findUrl(userText);
  if (url) {
    const page = await readPage(url, userNode);
    if (!page) return;
    turn.page = { url: page.url, title: page.title, text: page.text };
    if (userText.replace(url.match, "").replace(/[^a-z]/gi, "").length < 3) {
      turn.content = "Summarize this page for me.";   // the message was just the link
    }
  }
  history.push(turn);

  setState("thinking", images.length ? "Looking at image" : undefined);
  const node = addMessage("agent");
  const textEl = node.querySelector(".msg-text");
  textEl.innerHTML = `<span class="typing" aria-label="${aiName} is typing"><i></i><i></i><i></i></span>`;
  const controller = new AbortController();
  replyAbort = controller;

  let full = "";
  let buffer = "";
  let spokeFirst = false;
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // Only the newest turn carries its images; older ones are just mentioned.
      body: JSON.stringify({ messages: history.map((m, i) =>
        m.images && i < history.length - 1 ? { ...m, images: m.images.length } : m) }),
      signal: controller.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || err.detail || `Server error ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const text = decoder.decode(value, { stream: true });
      full += text;
      buffer += text;
      textEl.textContent = full;
      scrollDown();

      // Speak finished sentences as soon as they arrive.
      const [pieces, rest] = takeSpeakable(buffer, !spokeFirst);
      for (const piece of pieces) { speak(piece); spokeFirst = true; }
      buffer = rest;
    }
    speak(buffer);
    history.push({ role: "assistant", content: full });
    lastReply = full;
    addReplay(node, full);
  } catch (err) {
    if (err.name === "AbortError") {
      if (full) { history.push({ role: "assistant", content: full }); addReplay(node, full); }
      else { history.pop(); textEl.textContent = "Stopped."; }
    } else {
      history.pop();
      node.classList.add("error");
      textEl.textContent = /fetch|network/i.test(err.message)
        ? "Can't reach the server. Make sure server.py is running, then try again."
        : err.message;
      setState("error", "Something went wrong");
    }
  } finally {
    if (replyAbort === controller) replyAbort = null;
    if (state === "thinking") setState(speakingNow || speechQueue.length ? "speaking" : "idle");
    if (!controller.signal.aborted) { turnDone = true; maybeAutoListen(); }
  }
}

// ---------------------------------------------------------------- images
// Add an image with the button, by pasting, or by dropping it on the window.
// The server sends questions about it to the vision model, and "read the text"
// requests to the OCR model.
const MAX_IMAGES = 4;
const MAX_SIDE = 2000;            // big enough for small print, small enough to send quickly
const attachBtn = $("attach-btn");
const imageInput = $("image-input");
const trayEl = $("attach-tray");
const dropEl = $("drop-overlay");
let pendingImages = [];          // [{url, b64, name}] waiting to be sent

function takePendingImages() {
  const out = pendingImages;
  pendingImages = [];
  renderTray();
  return out;
}

// Shrink very large photos and convert to JPEG (on white, so transparent PNGs stay readable).
function loadImage(file) {
  return new Promise((resolve, reject) => {
    const src = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(img.naturalWidth * scale);
      canvas.height = Math.round(img.naturalHeight * scale);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(src);
      const url = canvas.toDataURL("image/jpeg", 0.92);
      resolve({ url, b64: url.split(",")[1], name: file.name || "image" });
    };
    img.onerror = () => { URL.revokeObjectURL(src); reject(new Error("unsupported")); };
    img.src = src;
  });
}

async function addImages(files) {
  const list = [...files].filter((f) => f.type.startsWith("image/") || /\.(heic|heif)$/i.test(f.name));
  if (!list.length) return;
  for (const file of list) {
    if (pendingImages.length >= MAX_IMAGES) { notice(`You can add up to ${MAX_IMAGES} images at a time.`); break; }
    try {
      pendingImages.push(await loadImage(file));
    } catch {
      notice(`I can't open "${file.name}". Try a PNG or JPEG image.`);
    }
  }
  renderTray();
  input.focus();
}

function renderTray() {
  trayEl.replaceChildren();
  pendingImages.forEach((im, i) => {
    const item = document.createElement("div");
    item.className = "attach-item";
    const img = document.createElement("img");
    img.src = im.url;
    img.alt = im.name;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.setAttribute("aria-label", `Remove ${im.name}`);
    rm.innerHTML = '<svg aria-hidden="true"><use href="#i-x"/></svg>';
    rm.onclick = () => { pendingImages.splice(i, 1); renderTray(); };
    item.append(img, rm);
    trayEl.appendChild(item);
  });
  trayEl.hidden = !pendingImages.length;
  sendBtn.disabled = !input.value.trim() && !pendingImages.length;
}

function showImages(node, images) {
  const wrap = document.createElement("div");
  wrap.className = "msg-images";
  for (const im of images) {
    const a = document.createElement("a");
    a.href = im.url;
    a.target = "_blank";
    a.rel = "noopener";
    const img = document.createElement("img");
    img.src = im.url;
    img.alt = im.name;
    a.appendChild(img);
    wrap.appendChild(a);
  }
  node.querySelector(".msg-body").appendChild(wrap);
  scrollDown();
}

attachBtn.onclick = () => imageInput.click();
imageInput.onchange = () => { addImages(imageInput.files); imageInput.value = ""; };

document.addEventListener("paste", (e) => {
  const files = [...(e.clipboardData?.files || [])];
  if (files.some((f) => f.type.startsWith("image/"))) { e.preventDefault(); addImages(files); }
});

let dragDepth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
window.addEventListener("dragenter", (e) => { if (hasFiles(e)) { dragDepth++; dropEl.hidden = false; } });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; dropEl.hidden = true; } });
window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
window.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  dropEl.hidden = true;
  addImages(e.dataTransfer.files);
});

// ---------------------------------------------------------------- creating pictures
// "Draw a cat on the moon", "create an image of...", "generate a logo for..."
const DRAW_VERBS = "draw|paint|sketch|illustrate|imagine|create|make|generate|design|render|show me";
const DRAW_NOUNS = "image|picture|photo|photograph|drawing|painting|illustration|sketch|logo|icon|poster|wallpaper|art|artwork|portrait|scene|cartoon|banner";
const DRAW_RE = new RegExp(`^(?:(?:hey|ok|okay)\\s+)?(?:remo[,\\s]+)?(?:(?:can|could|would) you\\s+|please\\s+|i want you to\\s+|i'd like you to\\s+)*` +
  `(?:(?:draw|paint|sketch|illustrate)\\b|(?:${DRAW_VERBS})\\s+(?:me\\s+)?(?:a|an|the|some|my|one|two|three)?\\s*(?:(?!of\\b)\\w+\\s+){0,3}(?:${DRAW_NOUNS})s?\\b)`, "i");
const wantsPicture = (text) => DRAW_RE.test(text.trim());

async function createPicture(userText) {
  if (replyAbort) replyAbort.abort();
  stopSpeaking();
  history.push({ role: "user", content: userText });
  setState("thinking", "Creating picture");
  const node = addMessage("agent");
  const textEl = node.querySelector(".msg-text");
  textEl.textContent = "Creating your picture…";
  const card = document.createElement("div");
  card.className = "gen-card loading";
  card.innerHTML = `<div class="gen-progress"><span></span></div><span class="gen-meta">Starting…</span>`;
  node.querySelector(".msg-body").insertBefore(card, node.querySelector(".msg-actions") || null);
  scrollDown();

  const controller = new AbortController();
  replyAbort = controller;
  const started = performance.now();
  try {
    const res = await fetch("/api/imagine", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: userText }),
      signal: controller.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `Server error ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "", result = null;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.error) throw new Error(ev.error);
        if (ev.progress != null) {
          card.querySelector(".gen-progress span").style.width = `${Math.round(ev.progress * 100)}%`;
          card.querySelector(".gen-meta").textContent = ev.label || `${Math.round(ev.progress * 100)}%`;
        }
        if (ev.url) result = ev;
      }
    }
    if (!result) throw new Error("The model finished without a picture.");
    const secs = ((performance.now() - started) / 1000).toFixed(0);
    card.className = "gen-card";
    card.innerHTML = `<a class="gen-image" target="_blank" rel="noopener"><img alt=""></a>
      <div class="gen-foot"><span class="gen-meta"></span><a class="text-btn gen-save" download>Download</a></div>`;
    card.querySelector(".gen-image").href = result.url;
    card.querySelector("img").src = result.url;
    card.querySelector("img").alt = result.prompt;
    card.querySelector(".gen-meta").textContent = `${result.width}×${result.height} · ${secs} s · ${imageModel}`;
    card.querySelector(".gen-save").href = result.url;
    card.querySelector("img").onload = scrollDown;
    textEl.textContent = "Here's your picture.";
    history.push({ role: "assistant", content: `(I created a picture for: ${result.prompt})` });
    say("Here's your picture.");
  } catch (err) {
    history.pop();
    card.remove();
    if (err.name === "AbortError") { textEl.textContent = "Stopped."; return; }
    node.classList.add("error");
    textEl.textContent = /fetch|network/i.test(err.message) ? "Can't reach the server." : err.message;
    setState("error", "Couldn't create picture");
    say("Sorry, I couldn't create that picture.");
  } finally {
    if (replyAbort === controller) replyAbort = null;
    if (state === "thinking") setState("idle");
  }
}

// ---------------------------------------------------------------- links
// Finds a web address in typed or spoken text. Speech-to-text often writes
// "example dot com", so that is turned back into "example.com" first.
const TLDS = "com|org|net|io|ai|dev|app|co|in|uk|us|edu|gov|info|me|tv|news|blog|tech|xyz|ly|gg|so|de|fr|jp|au|ca";
function findUrl(text) {
  const full = text.match(/https?:\/\/[^\s<>"']+/i);
  if (full) return { url: full[0].replace(/[.,!?)]+$/, ""), match: full[0] };
  const spoken = text.replace(/\s+dot\s+/gi, ".");
  const bare = spoken.match(new RegExp(`\\b(?:www\\.)?[a-z0-9-]+(?:\\.[a-z0-9-]+)*\\.(?:${TLDS})\\b(?:/[^\\s<>"']*)?`, "i"));
  if (bare) return { url: bare[0].replace(/[.,!?)]+$/, ""), match: bare[0] };
  return null;
}

async function readPage(found, userNode) {
  setState("thinking", "Reading page");
  const card = document.createElement("a");
  card.className = "link-card loading";
  card.href = /^https?:/i.test(found.url) ? found.url : "https://" + found.url;
  card.target = "_blank";
  card.rel = "noopener noreferrer";
  card.innerHTML = `<span class="link-icon" aria-hidden="true"><svg><use href="#i-globe"/></svg></span>
    <span class="link-body"><span class="link-title"></span><span class="link-meta"></span></span>`;
  card.querySelector(".link-title").textContent = "Reading page…";
  card.querySelector(".link-meta").textContent = found.url;
  userNode.querySelector(".msg-body").appendChild(card);
  scrollDown();

  try {
    const res = await fetch("/api/read", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: found.url }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `Error ${res.status}`);
    card.classList.remove("loading");
    card.href = data.url;
    card.querySelector(".link-title").textContent = data.title;
    card.querySelector(".link-meta").textContent =
      `${data.host} · ${data.words.toLocaleString()} words${data.truncated ? " · long page, read the first part" : ""}`;
    return data;
  } catch (err) {
    card.classList.remove("loading");
    card.classList.add("failed");
    card.querySelector(".link-title").textContent = "Couldn't read this page";
    const msg = /fetch|network/i.test(err.message) ? "Can't reach the server." : err.message;
    const node = addMessage("agent", msg);
    node.classList.add("error");
    setState("error", "Couldn't read page");
    say(msg);
    return null;
  }
}

function addReplay(node, text) {
  if (!text || !("speechSynthesis" in window)) return;
  const btn = node.querySelector(".replay");
  btn.hidden = false;
  btn.onclick = () => { stopSpeaking(); const was = settings.speak; settings.speak = true; speak(text); settings.speak = was; };
}

// ---------------------------------------------------------------- recording
async function startRecording(handoff = null) {
  stopMonitor();
  let stream = handoff && handoff.stream;
  try {
    stream = stream || await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
  } catch (e) {
    setState("error", "Microphone blocked");
    input.placeholder = "Allow microphone access for this page, then try again";
    if (settings.handsFree) setHandsFree(false, true);
    return;
  }

  const ctx = new AudioContext();
  const source = ctx.createMediaStreamSource(stream);
  // ScriptProcessor is old but works everywhere without a separate worklet file.
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  // When interrupting, keep the words said before the interrupt was detected.
  const chunks = handoff && handoff.rate === ctx.sampleRate ? [...handoff.preChunks] : [];
  const started = performance.now();
  let heardSpeech = Boolean(handoff);
  let lastLoud = performance.now();

  proc.onaudioprocess = (e) => {
    const data = e.inputBuffer.getChannelData(0);
    chunks.push(new Float32Array(data));
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / data.length);
    setLevel(Math.min(1, rms * 12).toFixed(2));
    const now = performance.now();
    if (rms > SPEECH_RMS) { heardSpeech = true; lastLoud = now; }
    // In hands-free mode, give up quietly if nobody speaks for a while.
    if (!heardSpeech && (now - started) / 1000 > HANDS_FREE_IDLE_SECONDS) {
      recorder.cancel();
      setState("idle", "Paused, nobody spoke");
      return;
    }
    const silentFor = (now - lastLoud) / 1000;
    if ((settings.autoStop && heardSpeech && silentFor > SILENCE_SECONDS) || (now - started) / 1000 > MAX_SECONDS) {
      recorder.stop();
    }
  };
  source.connect(proc);
  proc.connect(ctx.destination);

  let finished = false;
  const cleanup = () => {
    finished = true;
    proc.onaudioprocess = null;
    proc.disconnect(); source.disconnect();
    stream.getTracks().forEach((t) => t.stop());
    ctx.close();
    setLevel(0);
    recorder = null;
  };

  recorder = {
    cancel() { if (!finished) cleanup(); },
    async stop() {
      if (finished) return;
      const rate = ctx.sampleRate;
      cleanup();
      setState("thinking", "Transcribing");
      const pcm = toPcm16(chunks, rate);
      try {
        const res = await fetch("/api/transcribe", { method: "POST", body: pcm, headers: { "Content-Type": "application/octet-stream" } });
        const { text } = await res.json();
        if (handoff) falseInterrupts = text ? 0 : falseInterrupts + 1;
        if (handoff && falseInterrupts >= 2) {
          // Two interrupts in a row with no words: almost certainly Remo hearing itself through speakers.
          falseInterrupts = 0;
          setBargeIn(false, false);
          notice("Interrupt by talking is off: I kept hearing my own voice. Turn it back on when you use headphones.",
            "I turned off interrupting, because I kept hearing my own voice.");
          return;
        }
        if (!text) {
          setState("idle", "Didn't catch that");
          if (settings.handsFree) say("Sorry, I didn't catch that.");
          return;
        }
        if (handleCommand(text)) return;
        await ask(text);
      } catch {
        setState("error", "Server offline");
        say("I can't reach the server right now.");
      }
    },
  };
  setState("listening");
}

// Join chunks, resample to 16 kHz and convert to 16-bit PCM.
function toPcm16(chunks, fromRate) {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const pcmIn = new Float32Array(total);
  let offset = 0;
  for (const c of chunks) { pcmIn.set(c, offset); offset += c.length; }

  const ratio = fromRate / TARGET_RATE;
  const outLen = Math.floor(pcmIn.length / ratio);
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    // average the samples that fall into this output slot (simple low-pass)
    const start = Math.floor(i * ratio);
    const end = Math.min(pcmIn.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += pcmIn[j];
    const v = Math.max(-1, Math.min(1, sum / Math.max(1, end - start)));
    out[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
  }
  return out.buffer;
}

// ---------------------------------------------------------------- voice interrupt (barge-in)
// While Remo speaks, listen quietly for the user's voice. If they talk for a
// moment, stop Remo and record what they're saying. Needs headphones: through
// speakers the mic would hear Remo's own voice and interrupt itself.
let monitor = null;
let falseInterrupts = 0;   // interrupts that turned out to contain no words

function shouldMonitor() {
  return settings.bargeIn && state === "speaking" && !recorder;
}

function updateMonitor() {
  if (shouldMonitor()) startMonitor(); else stopMonitor();
}

async function startMonitor() {
  if (monitor) return;
  const m = { active: true };
  monitor = m;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
  } catch {
    monitor = null;
    setBargeIn(false, false);
    notice("Interrupt by talking needs microphone access, so I turned it off.", "");
    return;
  }
  if (!m.active || !shouldMonitor()) {   // speech ended while we waited for the mic
    stream.getTracks().forEach((t) => t.stop());
    if (monitor === m) monitor = null;
    return;
  }

  const ctx = new AudioContext();
  const source = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(2048, 1, 1);
  const pre = [];
  let preLen = 0;
  let loudMs = 0;

  m.stop = (keepStream) => {
    m.active = false;
    proc.onaudioprocess = null;
    proc.disconnect(); source.disconnect();
    ctx.close();
    if (!keepStream) stream.getTracks().forEach((t) => t.stop());
    if (monitor === m) monitor = null;
  };

  proc.onaudioprocess = (e) => {
    if (!m.active) return;
    const data = new Float32Array(e.inputBuffer.getChannelData(0));
    pre.push(data); preLen += data.length;
    while (preLen - pre[0].length > ctx.sampleRate * PRE_ROLL_SECONDS) preLen -= pre.shift().length;

    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / data.length);
    loudMs = rms > BARGE_RMS ? loudMs + (data.length / ctx.sampleRate) * 1000 : 0;
    if (loudMs >= BARGE_MS) {
      const handoff = { stream, preChunks: pre.slice(), rate: ctx.sampleRate };
      m.stop(true);
      interruptWith(handoff);
    }
  };
  source.connect(proc);
  proc.connect(ctx.destination);
}

function stopMonitor() {
  if (!monitor) return;
  if (monitor.stop) monitor.stop(false);
  else monitor.active = false;     // still waiting for getUserMedia
  monitor = null;
}

function interruptWith(handoff) {
  if (replyAbort) replyAbort.abort();
  stopSpeaking();
  turnDone = false;
  startRecording(handoff);
}

function setBargeIn(on, announce) {
  settings.bargeIn = on;
  localStorage.setItem("bargeIn", on);
  $("barge-in").checked = on;
  if (state === "speaking") setState("speaking"); else updateMonitor();
  if (announce) notice(on ? "Interrupt by talking is on. Use headphones so I don't hear myself." : "Interrupt by talking is off.", "");
}

// ---------------------------------------------------------------- hands-free + voice commands
function maybeAutoListen() {
  if (!settings.handsFree || !turnDone) return;
  if (speakingNow || speechQueue.length || recorder || replyAbort || state === "thinking") return;
  turnDone = false;
  setTimeout(() => { if (settings.handsFree && !recorder && state !== "thinking") startRecording(); }, 350);
}

function setHandsFree(on, quiet = false) {
  settings.handsFree = on;
  localStorage.setItem("handsFree", on);
  $("hands-free").checked = on;
  statusPill.classList.toggle("hands-free", on);
  if (!on && recorder) { recorder.cancel(); setState("idle"); }
  if (!quiet) notice(on ? "Hands-free on. I'll keep listening after each reply." : "Hands-free off.");
}

// Show a small centred note in the thread and (optionally) say it.
function notice(text, spoken = text) {
  emptyEl.hidden = true;
  const el = document.createElement("div");
  el.className = "notice msg-notice";
  el.setAttribute("role", "status");
  el.innerHTML = '<svg aria-hidden="true"><use href="#i-command"/></svg><span></span>';
  el.querySelector("span").textContent = text;
  chatEl.appendChild(el);
  scrollDown();
  if (spoken) say(spoken);
}

// Speak a short system phrase even when "read replies aloud" is off,
// then carry on listening in hands-free mode.
function say(text) {
  if (!("speechSynthesis" in window)) { turnDone = true; maybeAutoListen(); return; }
  turnDone = true;
  const was = settings.speak;
  settings.speak = true;
  speak(text);
  settings.speak = was;
}

const COMMANDS = [
  { re: /^(stop|stop (talking|speaking|it)|be quiet|quiet|shut up|cancel|never ?mind)$/, run: () => {
      stopEverything(); notice("Stopped.", "");
      turnDone = true; maybeAutoListen();
  } },
  { re: /^(good ?bye|bye|stop listening|that'?s all|hands[- ]?free off|turn off hands[- ]?free|exit)$/, run: () => {
      setHandsFree(false, true); notice("Hands-free off. Bye for now!");
  } },
  { re: /^(hands[- ]?free( mode)?( on)?|turn on hands[- ]?free|keep listening)$/, run: () => setHandsFree(true) },
  { re: /^(interrupt (mode )?on|turn on interrupt(ions)?|let me interrupt( you)?|headphones on)$/, run: () => {
      setBargeIn(true, false);
      notice("Interrupt by talking is on. Use headphones so I don't hear myself.", "Okay. Just start talking to interrupt me. Please use headphones.");
  } },
  { re: /^(interrupt (mode )?off|turn off interrupt(ions)?|headphones off)$/, run: () => {
      setBargeIn(false, false); notice("Interrupt by talking is off.");
  } },
  { re: /^((use|switch to|change to)( a)? )?(female|woman'?s?|girl'?s?|lady'?s?)( voice)?$/, run: () => {
      if (!voicesFor("female").length) return notice("No woman's voice is installed on this computer.");
      setGender("female", false); notice(`Voice changed to ${currentVoiceInfo().name}.`, `Okay, I'm ${aiName} with a new voice.`);
  } },
  { re: /^((use|switch to|change to)( a)? )?(male|man'?s?|men'?s?|boy'?s?)( voice)?$/, run: () => {
      if (!voicesFor("male").length) return notice("No man's voice is installed on this computer.");
      setGender("male", false); notice(`Voice changed to ${currentVoiceInfo().name}.`, `Okay, I'm ${aiName} with a new voice.`);
  } },
  { re: /^(change|next|another|different) voice$/, run: () => {
      const list = voicesFor(settings.gender);
      const i = list.findIndex((d) => d.voice.name === settings.voice);
      const next = list[(i + 1) % list.length];
      setVoice(next.voice.name, false);
      notice(`Voice changed to ${next.name} (${next.accent}).`, `Hi, I'm ${aiName}. This is my new voice.`);
  } },
  { re: /^(repeat( that| it)?|say (that|it) again|what did you say|come again)$/, run: () => {
      if (lastReply) { notice("Repeating the last answer.", ""); say(lastReply); }
      else notice("There's nothing to repeat yet.");
  } },
  { re: /^(new (conversation|chat)|start over|clear( the)? (chat|conversation)|reset)$/, run: () => {
      resetConversation(); notice("Started a new conversation.");
  } },
  { re: /^(speak |talk )?(faster|quicker|speed up)$/, run: () => changeRate(+0.2) },
  { re: /^(speak |talk )?(slower|slow down)$/, run: () => changeRate(-0.2) },
  { re: /^(mute|stop reading( replies)?( aloud)?|text only)$/, run: () => {
      settings.speak = false; localStorage.setItem("speak", false); $("speak-replies").checked = false;
      notice("Muted. I'll only show replies on screen.", "Muted.");
  } },
  { re: /^(unmute|read (replies )?aloud|speak (again|out loud))$/, run: () => {
      settings.speak = true; localStorage.setItem("speak", true); $("speak-replies").checked = true;
      notice("Unmuted. I'll read replies aloud.");
  } },
  { re: /^(open|show) (the )?settings$/, run: () => { toggleSidebar(true); notice("Settings opened.", "Opening settings."); } },
  { re: /^(close|hide) (the )?settings$/, run: () => { toggleSidebar(false); notice("Settings closed.", "Done."); } },
  { re: /^(help|what can you do|what can i say|(list |show )?(voice )?commands)$/, run: () => {
      notice("Voice commands: summarize a web address, man's voice or woman's voice, change voice, hands free on, interrupt on, stop, repeat that, new conversation, speak faster or slower, mute, unmute, open settings, and goodbye.",
        "You can say: summarize, then a web address, or man's voice, woman's voice, change voice, hands free on, interrupt on, stop, repeat that, new conversation, speak faster, speak slower, mute, unmute, open settings, or goodbye. Or just ask me a question.");
  } },
];

// Returns true if the transcript was a command (and runs it).
function handleCommand(raw) {
  const text = raw.toLowerCase()
    .replace(new RegExp(`^(hey |ok |okay )?${aiName.toLowerCase()}[,!.]?\\s*`), "") // "Remo, stop"
    .replace(/[^\w\s'-]/g, " ")
    .replace(/\b(please|now|thanks|thank you)\b/g, " ")
    .replace(/\s+/g, " ").trim();
  if (!text || text.split(" ").length > 6) return false; // long sentences are questions
  const cmd = COMMANDS.find((c) => c.re.test(text));
  if (!cmd) return false;
  addMessage("user", raw);
  cmd.run();
  if (state === "thinking") setState("idle");
  return true;
}

function changeRate(delta) {
  settings.rate = Math.round(Math.min(1.6, Math.max(0.8, settings.rate + delta)) * 10) / 10;
  localStorage.setItem("rate", settings.rate);
  $("rate").value = settings.rate;
  $("rate-out").textContent = settings.rate.toFixed(1) + "×";
  notice(`Speaking speed ${settings.rate.toFixed(1)}×.`, delta > 0 ? "Okay, I'll speak faster." : "Okay, I'll slow down.");
}

function resetConversation() {
  if (replyAbort) replyAbort.abort();
  stopSpeaking();
  history.length = 0;
  lastReply = "";
  pendingImages = [];
  renderTray();
  chatEl.querySelectorAll(".msg, .msg-notice").forEach((m) => m.remove());
  emptyEl.hidden = false;
}

// ---------------------------------------------------------------- inputs
function toggleMic() {
  if (state === "listening") { recorder && recorder.stop(); return; }
  // Tapping while it's thinking or talking interrupts and starts listening.
  if (replyAbort) replyAbort.abort();
  stopSpeaking();
  startRecording();
}
micBtn.onclick = toggleMic;
orbBtn.onclick = toggleMic;

document.querySelectorAll(".chip").forEach((chip) => {
  chip.onclick = () => {
    if ("image" in chip.dataset) { imageInput.click(); return; }
    if ("draw" in chip.dataset) { input.value = "Draw a picture of "; sendBtn.disabled = false; input.focus(); return; }
    if (chip.dataset.fill) {          // e.g. "Summarize https://" — let the user finish it
      input.value = chip.dataset.fill;
      sendBtn.disabled = false;
      input.focus();
      return;
    }
    ask(chip.dataset.prompt);
  };
});

input.addEventListener("input", () => { sendBtn.disabled = !input.value.trim() && !pendingImages.length; });

composer.onsubmit = (e) => {
  e.preventDefault();
  const text = input.value;
  input.value = "";
  sendBtn.disabled = true;
  if (!pendingImages.length && handleCommand(text)) return;
  ask(text);
};

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (!menuEl.hidden) { closeVoiceMenu(true); return; }
    if ($("sidebar").classList.contains("open")) { toggleSidebar(false); return; }
    if (state !== "idle") stopEverything();
    return;
  }
  if (e.code !== "Space" || e.repeat) return;
  const tag = document.activeElement && document.activeElement.tagName;
  if (["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(tag)) return;
  e.preventDefault();
  toggleMic();
});
