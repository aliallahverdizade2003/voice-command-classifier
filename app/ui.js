import {createBatch} from "./batch.js";
import {createReports, profileName} from "./reports.js";

const el = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("fa-IR");
const percent = new Intl.NumberFormat("fa-IR", { style: "percent", maximumFractionDigits: 1 });
const clock = new Intl.DateTimeFormat("fa-IR", { dateStyle: "short", timeStyle: "short" });
let current;
let phase = "loading";
let recording;
let selectedCommand = null;
let recordingUrl;
let labMode = false, lastTest, lastMicSettings, labPcm;
const MODEL_RATE = 16000;
const canRecord = Boolean(navigator.mediaDevices?.getUserMedia && window.AudioWorkletNode);

function commandName(label) {
  if (label === "14_negative") return "بدون فرمان";
  if (!label) return "بدون تشخیص";
  return label.slice(3).replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

async function request(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "ارتباط با اپ قطع شد.");
  return payload;
}

function status(text, error = false) {
  if (labMode) {
    if (error) labMessage(text);
    return;
  }
  el("message").textContent = text;
  el("message").classList.toggle("error", error);
}

const keys = ["baseline", "paired", "temporal"];
const negative = "14_negative";
const reports = createReports({el, number, percent, commandName, request, keys});
const deviceName = value => Array.from(el("device").options).find(o => o.value === value)?.text || "";
const selectedFilters = () => el("process-mode").value === "speech" ? "speech" :
  [...document.querySelectorAll("#filters input:checked")].map(x => x.value).join("-");

function updateProfile() {
  const profile = selectedFilters();
  if (!profile) el("with-filters").checked = false;
  el("with-filters").disabled = phase !== "ready" || !profile;
  el("active-filters").textContent = profile ? profileName(profile) + " · انتخاب در تب آزمایشگاه" :
    "برای مقایسه، یک فیلتر را در آزمایشگاه روشن کن.";
}

function setPhase(value) {
  phase = value;
  const busy = ["loading", "starting", "processing", "saving", "recording"].includes(value);
  document.querySelectorAll(".lab-nav button").forEach(button => button.disabled = busy);
  for (const id of ["lab-record", "record"]) {
    el(id).disabled = !canRecord || (phase !== "ready" && phase !== "recording");
    el(id).textContent = phase === "recording" ? "پایان ضبط" :
      phase === "processing" ? "در حال تحلیل…" : id === "record" ? "ضبط آزاد" : "شروع ضبط";
  }
  el("lab-pick").disabled = busy;
  el("lab-last").disabled = busy || !lastTest;
  el("open-lab").disabled = busy;
  el("process-mode").disabled = busy;
  el("batch-pick").disabled = busy;
  el("batch-run").disabled = busy || !batch.hasFiles();
  el("batch-clear").disabled = busy;
  el("voice-enroll").disabled = busy || !batch.hasFiles();
  el("voice-clear").disabled = busy;
  el("compare-repeats").disabled = busy;
  document.querySelectorAll("#filters input").forEach(x => x.disabled = busy);
  if (labMode && value === "starting") {
    labMessage("در انتظار میکروفون…");
  }
  if (labMode && value === "recording") labMessage("در حال ضبط، حالا فرمان را بگو.");
  for (const choice of el("command-choices").querySelectorAll("button")) {
    choice.disabled = !canRecord || phase !== "ready";
    choice.classList.toggle("selected", choice.value === selectedCommand);
  }
  for (const id of ["participant", "device", "audio-file", "file-command", "file-submit"]) {
    el(id).disabled = phase !== "ready";
  }
  updateProfile();
  el("microphone").disabled = !canRecord || phase !== "ready";
  el("reset-history").disabled = !current?.total || busy;
  for (const id of ["level", "timer", "lab-level", "lab-timer"]) el(id).hidden = phase !== "recording";
  document.querySelector(".command-test").classList.toggle("recording", phase === "recording");
  el("lab-record").classList.toggle("recording", phase === "recording");
}

function cells(row, value, style = "") {
  const cell = row.insertCell();
  cell.textContent = value;
  if (style) cell.className = style;
}

function append(parent, tag, text, className = "") {
  const item = document.createElement(tag);
  item.textContent = text;
  if (className) item.className = className;
  parent.append(item);
  return item;
}

function decision(pred) {
  if (!pred) return "—";
  if (pred.command) return commandName(pred.command);
  return pred.reason === "quiet" ? "صدای ضعیف" : pred.candidate === negative ? "بدون فرمان" : "رد شد";
}

function verdict(pred, actual) {
  if (!pred || !actual) return "";
  return (pred.command || negative) === actual ? "good" : "bad";
}

function resultCard(parent, key, pred, actual, filtered) {
  const card = append(parent, "div", "", "result-card");
  const header = append(card, "div", "", "result-head");
  const previous = key === "temporal" && pred && !pred.personal && pred.model_id !== current.temporal_default_id;
  const name = previous ? "کانولوشن زمانی · نسخهٔ قبلی" : current.models[key].name;
  append(header, "span", name + (pred?.personal ? " · شخصی" : ""), "result-label");
  const mark = verdict(pred, actual);
  if (mark) append(header, "span", mark === "good" ? "درست" : "اشتباه", "badge " + mark);
  const title = append(card, "div", "", "result-head");
  append(title, "bdi", decision(pred), "prediction");
  if (pred?.confidence != null) {
    if (pred.via_templates) {
      append(title, "span", "تطبیق صدا", "score");
      append(card, "div", "گزینهٔ اول شبکه · " + commandName(pred.candidate) + " · " +
        percent.format(pred.confidence), "confidence");
    } else {
      append(title, "span", percent.format(pred.confidence), "score");
    }
    if (pred.reason === "low_confidence") {
      append(card, "div", "گزینهٔ ردشده · " + commandName(pred.candidate), "confidence");
    }
    if (pred.runner_up) {
      append(card, "div", "گزینهٔ دوم · " + commandName(pred.runner_up) + " · " +
        percent.format(pred.runner_confidence), "confidence");
    }
  }
  if (filtered) {
    const score = filtered.via_templates ? " · تطبیق صدا" :
      filtered.confidence == null ? "" : " · " + percent.format(filtered.confidence);
    const ok = verdict(filtered, actual);
    append(card, "div", "با فیلتر · " + decision(filtered) + score +
      (ok ? ok === "good" ? " · درست" : " · اشتباه" : ""), "variant " + ok);
  }
}

function render(data) {
  current = data;
  batch.updateProfile(data.personal);
  el("version").textContent = data.version === "source" ? "Local" : data.version;
  el("total").textContent = number.format(data.stats.baseline.total);
  for (const key of keys) {
    const accuracy = data.stats[key].accuracy;
    el("accuracy-" + key).textContent = accuracy == null ? "—" : percent.format(accuracy);
  }
  el("history-table").replaceChildren();
  el("empty-history").hidden = data.history.length > 0;
  el("history-wrap").hidden = data.history.length === 0;
  for (const entry of data.history) {
    const row = el("history-table").insertRow();
    const p = entry.prediction;
    cells(row, clock.format(new Date(entry.time)));
    const source = p.source === "microphone" ? "میکروفون" : p.source === "wav" ? "فایل WAV" : "—";
    cells(row, source + (p.device ? " · " + deviceName(p.device) : ""));
    cells(row, entry.actual ? commandName(entry.actual) : entry.correct === null ? "ثبت نشده" : "—");
    for (const key of keys) {
      cells(row, decision(p.outputs[key]) + (p.outputs[key]?.personal ? " · شخصی" : ""),
            verdict(p.outputs[key], entry.actual));
    }
  }
  const last = data.pending || data.history[0];
  const result = last?.prediction;
  el("actual-label").textContent = last ? (last.actual ? "فرمان واقعی · " + commandName(last.actual) :
    data.pending ? "ضبط آزاد · فرمان واقعی را ثبت کن." : "آزمون قبلی") +
    (result.profile ? " | " + profileName(result.profile) : "") :
    "یک صدا ضبط کن یا فایل بده تا نتیجه‌ها را کنار هم ببینی.";
  el("model-results").replaceChildren();
  if (last) {
    for (const key of keys) resultCard(el("model-results"), key, result.outputs[key], last.actual, result.filtered?.[key]);
  }
  el("feedback").hidden = !data.pending;
  if (!data.pending) el("actual").value = "";
  setPhase(data.pending ? "feedback" : "ready");
}

function closeRecorder(session) {
  clearInterval(session.clock);
  clearTimeout(session.limit);
  session.stream.getTracks().forEach((track) => track.stop());
  session.context.close().catch(() => {});
}

async function refreshMicrophones() {
  if (typeof navigator.mediaDevices?.enumerateDevices !== "function") return;
  const select = el("microphone");
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const selected = select.value;
    const inputs = devices.filter((device) =>
      device.kind === "audioinput" && device.deviceId && device.label &&
      !["default", "communications"].includes(device.deviceId));
    select.replaceChildren(new Option("پیش‌فرض سیستم", ""));
    for (const device of inputs) select.add(new Option(device.label, device.deviceId));
    if (inputs.some((device) => device.deviceId === selected)) select.value = selected;
  } catch {
    // Recording can still use the system input if device enumeration is unavailable.
  }
}

async function startRecording(expected = null) {
  if (phase !== "ready" || !canRecord) return;
  selectedCommand = expected;
  const deviceId = el("microphone").value;
  pauseAudio();
  setPhase("starting");
  status("در انتظار دسترسی به میکروفون…");
  let stream, context;
  try {
    const audio = { channelCount: 1, autoGainControl: false, echoCancellation: false, noiseSuppression: false };
    if (deviceId) audio.deviceId = { exact: deviceId };
    stream = await navigator.mediaDevices.getUserMedia({ audio });
    const track = stream.getAudioTracks()[0];
    const inputLabel = track.label ? "ورودی این ضبط · " + track.label : "";
    if (!labMode) el("active-microphone").textContent = inputLabel;
    void refreshMicrophones();
    context = new AudioContext();
    await context.audioWorklet.addModule("/capture.js");
    const worklet = new AudioWorkletNode(context, "voice-command-recorder");
    const quiet = context.createGain();
    quiet.gain.value = 0;
    const mic = context.createMediaStreamSource(stream);
    mic.connect(worklet).connect(quiet).connect(context.destination);
    await context.resume();
    const session = { stream, context, worklet, mic, quiet, chunks: [], frames: 0, inputLabel,
                      settings: {...track.getSettings?.(), contextRate: context.sampleRate},
                      started: performance.now(), expected, participant: el("participant").value };
    session.done = new Promise((resolve) => {
      worklet.port.onmessage = ({ data }) => {
        if (data.type === "done") {
          resolve();
          return;
        }
        session.chunks.push(data.samples);
        session.frames += data.samples.length;
        let peak = 0;
        for (const sample of data.samples) peak = Math.max(peak, Math.abs(sample));
        el("lab-level").value = el("level").value = Math.min(1, peak * 2.4);
      };
    });
    recording = session;
    el("lab-level").value = el("level").value = 0;
    el("lab-timer").textContent = el("timer").textContent = "00:00";
    session.clock = setInterval(() => {
      const elapsed = Math.floor((performance.now() - session.started) / 1000);
      el("lab-timer").textContent = el("timer").textContent = String(Math.floor(elapsed / 60)).padStart(2, "0") + ":" + String(elapsed % 60).padStart(2, "0");
    }, 250);
    session.limit = setTimeout(stopRecording, 59000);
    setPhase("recording");
    if (!labMode) el("record").scrollIntoView({block:"nearest"});
    status(expected === "14_negative" ? "حرف عادی بزن یا صدای محیط را ضبط کن." :
      expected ? "حالا بگو " + commandName(expected) : "حالا فرمان را بگو.");
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    if (context) await context.close().catch(() => {});
    selectedCommand = null;
    setPhase("ready");
    if (!labMode) el("active-microphone").textContent = "";
    status(error.name === "OverconstrainedError" || error.name === "NotFoundError"
      ? "میکروفون انتخاب‌شده پیدا نشد. ورودی دیگری انتخاب کن."
      : "میکروفون در دسترس نیست. اجازهٔ دسترسی آن را در مرورگر بررسی کن.", true);
  }
}

async function stopRecording() {
  if (phase !== "recording") return;
  const session = recording;
  recording = null;
  setPhase("processing");
  status("در حال تحلیل صدا…");
  try {
    session.worklet.port.postMessage("stop");
    let timer;
    try {
      await Promise.race([session.done, new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("ضبط کامل نشد. دوباره تلاش کن.")), 3000);
      })]);
    } finally {
      clearTimeout(timer);
    }
    if (!session.frames) throw new Error("صدایی دریافت نشد. ضبط را دوباره شروع کن.");
    session.stream.getTracks().forEach((track) => track.stop());
    const samples = await recordingSamples(session);
    const pcm = encodePcm(samples);
    if (labMode) {
      setPhase("ready");
      useLab(pcm, session.inputLabel || "ضبط آزمایشگاه", session.settings);
      return;
    }
    lastTest = pcm;
    lastMicSettings = session.settings;
    showRecording(pcm);
    const next = await predictPcm(pcm, session.expected, session.participant, "microphone");
    selectedCommand = null;
    render(next);
    if (window.innerWidth <= 760) el("result-heading").scrollIntoView({block:"start"});
    else if (!session.expected) el("feedback").scrollIntoView({block:"nearest"});
    status(session.expected ? "نتیجهٔ تست خودکار ثبت شد." : "برای شروع آزمون بعدی، نتیجه را تأیید کن.");
  } catch (error) {
    selectedCommand = null;
    try { render(await request("/api/state")); } catch { setPhase("ready"); }
    status(error.message, true);
  } finally {
    closeRecorder(session);
  }
}

async function recordingSamples(session) {
  const rate = session.context.sampleRate;
  const input = new AudioBuffer({ numberOfChannels: 1, length: session.frames, sampleRate: rate });
  let offset = 0;
  for (const chunk of session.chunks) {
    input.copyToChannel(chunk, 0, offset);
    offset += chunk.length;
  }
  if (rate === MODEL_RATE) return input.getChannelData(0);
  const length = Math.max(1, Math.round(session.frames * MODEL_RATE / rate));
  const offline = new OfflineAudioContext(1, length, MODEL_RATE);
  const source = offline.createBufferSource();
  source.buffer = input;
  source.connect(offline.destination);
  source.start();
  return (await offline.startRendering()).getChannelData(0);
}

function encodePcm(samples) {
  const pcm = new ArrayBuffer(samples.length * 2);
  const view = new DataView(pcm);
  for (let i = 0; i < samples.length; i++) {
    const value = Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32768)));
    view.setInt16(i * 2, value, true);
  }
  return pcm;
}

function clearRecordingPreview() {
  const audio = el("recorded-audio");
  audio.pause();
  audio.removeAttribute("src");
  if (recordingUrl) URL.revokeObjectURL(recordingUrl);
  recordingUrl = undefined;
  el("download-recording").removeAttribute("href");
  el("recording-preview").hidden = true;
}

function wavURL(pcm) {
  const header = new DataView(new ArrayBuffer(44));
  header.setUint32(0, 0x52494646);
  header.setUint32(4, 36 + pcm.byteLength, true);
  header.setUint32(8, 0x57415645);
  header.setUint32(12, 0x666d7420);
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true);
  header.setUint16(22, 1, true);
  header.setUint32(24, MODEL_RATE, true);
  header.setUint32(28, MODEL_RATE * 2, true);
  header.setUint16(32, 2, true);
  header.setUint16(34, 16, true);
  header.setUint32(36, 0x64617461);
  header.setUint32(40, pcm.byteLength, true);
  return URL.createObjectURL(new Blob([header.buffer, pcm], { type: "audio/wav" }));
}

function showRecording(pcm) {
  if (recordingUrl) URL.revokeObjectURL(recordingUrl);
  recordingUrl = wavURL(pcm);
  el("recorded-audio").src = recordingUrl;
  el("download-recording").href = recordingUrl;
  el("recording-preview").hidden = false;
}

function predictPcm(pcm, expected, participant, source) {
  const headers = { "Content-Type": "application/octet-stream", "X-Sample-Rate": String(MODEL_RATE),
                    "X-Audio-Source": source, "X-Temporal-Id": current.models.temporal.id };
  if (expected) headers["X-Expected-Command"] = expected;
  if (participant) headers["X-Study-Participant"] = participant;
  if (el("device").value) headers["X-Device"] = el("device").value;
  if (el("with-filters").checked) headers["X-Profile"] = selectedFilters();
  return request("/api/predict", { method: "POST", headers, body: pcm });
}

// Keep already compatible PCM unchanged, including WAV files exported from the recorder.
function nativeWavPcm(buffer, header) {
  const end = header.getUint32(4, true) + 8;
  if (end > buffer.byteLength) return null;
  let compatible = false;
  let data;
  for (let offset = 12; offset + 8 <= end;) {
    const kind = header.getUint32(offset);
    const size = header.getUint32(offset + 4, true);
    const start = offset + 8;
    if (start + size > end) return null;
    if (kind === 0x666d7420 && size >= 16) {
      compatible = header.getUint16(start, true) === 1 && header.getUint16(start + 2, true) === 1 &&
        header.getUint32(start + 4, true) === MODEL_RATE && header.getUint16(start + 12, true) === 2 &&
        header.getUint16(start + 14, true) === 16;
    } else if (kind === 0x64617461 && size % 2 === 0) {
      data = { start, size };
    }
    if (compatible && data) return buffer.slice(data.start, data.start + data.size);
    offset = start + size + size % 2;
  }
  return null;
}

async function decodeWav(file) {
  const buffer = await file.arrayBuffer();
  const header = new DataView(buffer);
  if (header.getUint32(0) !== 0x52494646 || header.getUint32(8) !== 0x57415645) {
    throw new Error("محتوای فایل باید WAV باشد. آن را با گزینهٔ WAV در ضبط‌کننده ذخیره کن.");
  }
  const native = nativeWavPcm(buffer, header);
  if (native !== null) return native;
  let decoded;
  try {
    decoded = await new OfflineAudioContext(1, 1, MODEL_RATE).decodeAudioData(buffer);
  } catch {
    throw new Error("این فایل WAV باز نشد. در ضبط‌کننده WAV (lossless) را انتخاب کن.");
  }
  if (decoded.length > 60 * MODEL_RATE) {
    throw new Error("مدت فایل باید بیشتر از صفر و حداکثر ۶۰ ثانیه باشد.");
  }
  const mono = new Float32Array(decoded.length);
  for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
    const samples = decoded.getChannelData(channel);
    for (let i = 0; i < mono.length; i++) mono[i] += samples[i] / decoded.numberOfChannels;
  }
  return encodePcm(mono);
}

async function testFile(event) {
  event.preventDefault();
  const file = el("audio-file").files[0];
  const expected = el("file-command").value;
  const participant = el("participant").value;
  if (phase !== "ready" || !file || !expected) return;
  const message = el("file-message");
  message.classList.remove("error");
  message.textContent = "در حال تحلیل فایل…";
  setPhase("processing");
  try {
    if (!/\.wav$/i.test(file.name) || file.size < 12 || file.size > 64 * 1024 * 1024) {
      throw new Error("یک فایل WAV معتبر با حجم کمتر از ۶۴ مگابایت انتخاب کن.");
    }
    const pcm = await decodeWav(file);
    if (!pcm.byteLength || pcm.byteLength > 60 * MODEL_RATE * 2) {
      throw new Error("مدت فایل باید بیشتر از صفر و حداکثر ۶۰ ثانیه باشد.");
    }
    const next = await predictPcm(pcm, expected, participant, "wav");
    lastTest = pcm;
    lastMicSettings = null;
    el("active-microphone").textContent = "";
    showRecording(pcm);
    render(next);
    if (window.innerWidth <= 760) el("result-heading").scrollIntoView({block:"start"});
    message.textContent = "نتیجهٔ فایل در تاریخچه و گزارش ثبت شد.";
  } catch (error) {
    try { render(await request("/api/state")); } catch { setPhase("ready"); }
    message.classList.add("error");
    message.textContent = error.message;
  }
}

async function sendFeedback(event) {
  event.preventDefault();
  if (!current?.pending || phase !== "feedback" || !el("actual").value) return;
  setPhase("saving");
  try {
    const next = await request("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: current.pending.id, time: current.pending.time, actual: el("actual").value }),
    });
    render(next);
    status("بازخورد ثبت شد.");
  } catch (error) {
    try { render(await request("/api/state")); } catch { setPhase("feedback"); }
    status(error.message, true);
  }
}

async function resetHistory() {
  if (!current?.total || !["ready", "feedback"].includes(phase)) return;
  if (!confirm("همهٔ آزمون‌های این مدل اصلی، از جمله مقایسه‌های قدیمی، پاک شوند؟ این کار برگشت‌پذیر نیست.")) return;
  const previous = phase;
  const message = el("history-message");
  message.textContent = "";
  message.classList.remove("error");
  setPhase("saving");
  try {
    const next = await request("/api/reset-history", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ confirm: true }),
    });
    clearRecordingPreview();
    lastTest = labPcm = lastMicSettings = null;
    el("active-microphone").textContent = "";
    el("capture-details").hidden = true;
    clearResults();
    batch.clear();
    el("lab-source").textContent = "فایل یا صدای جدیدی انتخاب کن.";
    labMessage("");
    el("audio-file").value = "";
    el("file-name").textContent = "فایلی انتخاب نشده";
    status("");
    el("file-message").textContent = "";
    render(next);
    message.textContent = "سابقه و آمار صفر شد.";
  } catch (error) {
    try { render(await request("/api/state")); } catch { setPhase(previous); }
    message.classList.add("error");
    message.textContent = error.message;
  }
}

el("reset-history").addEventListener("click", resetHistory);
el("audio-file").addEventListener("change", () => {
  el("file-name").textContent = el("audio-file").files[0]?.name || "فایلی انتخاب نشده";
});
el("file-test").addEventListener("submit", testFile);
el("record").addEventListener("click", () => phase === "recording" ? stopRecording() : startRecording());
el("feedback").addEventListener("submit", sendFeedback);

addEventListener("pagehide", (event) => {
  if (recording) closeRecorder(recording);
  if (recordingUrl && !event.persisted) URL.revokeObjectURL(recordingUrl);
});

const batch = createBatch({el, commandName, decision, keys, number, request, setPhase,
                           models: () => current.models, labels: () => current.labels,
                           decodeWav, selectedFilters, profileName, pauseAudio, render});

setPhase("loading");
try {
  const data = await request("/api/state");
  status("");
  for (const label of data.labels) {
    el("actual").append(new Option(commandName(label), label));
    el("file-command").append(new Option(commandName(label), label));
    const choice = document.createElement("button");
    choice.type = "button";
    choice.className = "secondary";
    choice.value = label;
    choice.dir = label === "14_negative" ? "rtl" : "ltr";
    choice.textContent = commandName(label);
    choice.addEventListener("click", () => startRecording(label));
    el("command-choices").append(choice);
  }
  render(data);
  if (canRecord) {
    el("mic-settings").hidden = false;
    navigator.mediaDevices.addEventListener("devicechange", refreshMicrophones);
    void refreshMicrophones();
  } else {
    status("این مرورگر از ضبط محلی پشتیبانی نمی‌کند. اپ را با Chrome یا Edge به‌روز باز کن.", true);
  }
} catch (error) {
  status(error.message, true);
}

const results = el("lab-results");
let generation = 0;
function labMessage(text) { el("lab-info").textContent = text; }
function pauseAudio() { document.querySelectorAll("audio").forEach(a => a.pause()); }
function switchView(view) {
  if (!current) return;
  pauseAudio();
  labMode = view === "lab";
  for (const name of ["test", "lab", "report"]) {
    el(name).hidden = name !== view;
    el(name + "-tab").setAttribute("aria-pressed", String(name === view));
  }
  setPhase(labMode ? "ready" : current.pending ? "feedback" : "ready");
  if (view === "report") reports.open(current);
}
for (const name of ["test", "lab", "report"]) el(name + "-tab").onclick = () => switchView(name);
el("open-lab").onclick = () => {
  switchView("lab");
  useLab(lastTest, "آخرین ورودی آزمون", lastMicSettings);
  el("lab").scrollIntoView({block:"start"});
};
el("lab-record").onclick = () => {
  pauseAudio();
  if (recording) stopRecording();
  else startRecording();
};
el("lab-last").onclick = () => useLab(lastTest, "آخرین ورودی آزمون", lastMicSettings);
el("lab-pick").onclick = () => el("lab-file").click();
el("lab-file").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = "";
  setPhase("processing");
  try {
    if (file.size < 12 || file.size > 64*1024*1024) throw Error("حجم فایل معتبر نیست.");
    useLab(await decodeWav(file), file.name);
  } catch (e) { labMessage(e.message); }
  finally { setPhase("ready"); }
};
function useLab(pcm, name, settings) {
  if (!pcm.byteLength || pcm.byteLength > MODEL_RATE*120 || pcm.byteLength%2) {
    labMessage("یک فایل WAV سالم تا ۶۰ ثانیه انتخاب کن.");
    return;
  }
  el("capture-details").hidden = !settings;
  if (settings) {
    const onOff = value => value == null ? "نامشخص" : value ? "روشن" : "خاموش";
    el("capture-values").textContent = [
      "نرخ ورودی " + (settings.sampleRate ? number.format(settings.sampleRate) + " هرتز" : "نامشخص"),
      "تعداد کانال " + (settings.channelCount ?? "نامشخص"),
      "نرخ مرورگر " + number.format(settings.contextRate) + " هرتز",
      "تنظیم خودکار بلندی " + onOff(settings.autoGainControl),
      "حذف اکو " + onOff(settings.echoCancellation),
      "کاهش نویز " + onOff(settings.noiseSuppression)
    ].join(" · ");
  }
  labPcm = pcm;
  el("lab-source").textContent = name;
  compare();
}
function applyMode() {
  const speech = el("process-mode").value === "speech";
  el("filters").hidden = speech;
  el("speech-guide").hidden = !speech;
  updateProfile();
  batch.invalidate();
  compare();
}
el("process-mode").onchange = el("filters").onchange = applyMode;
function clearResults() {
  generation++;
  results.querySelectorAll("audio").forEach(a => { a.pause(); URL.revokeObjectURL(a.src); });
  results.replaceChildren();
  results.hidden = true;
  el("lab-diagnostics").hidden = true;
}

async function compare() {
  if (!labPcm) return;
  clearResults();
  const version = generation;
  const filters = selectedFilters().replaceAll("-", " ");
  labMessage("در حال مقایسه…");
  try {
    const data = await request("/api/lab", {method:"POST", body:labPcm,
      headers:{"Content-Type":"application/octet-stream","X-Filters":filters}});
    if (version !== generation) return;
    renderDiagnostic(data.diagnostics, filters === "speech");
    const after = Uint8Array.from(atob(data.audio), c => c.charCodeAt(0)).buffer;
    results.append(soundCard("صدای خام", labPcm, data.before, "#425c87", data.spectra[0]),
                   soundCard("پس از پردازش", after, data.after, "#00796c", data.spectra[1]));
    results.hidden = false;
    labMessage(selectedFilters() ? "دو صدا را پخش کن و نتیجهٔ هر مدل را مقایسه کن." : "همهٔ فیلترها خاموش‌اند.");
  } catch (e) { if (version === generation) labMessage(e.message); }
}
function renderDiagnostic(d, speech) {
  const line = el("lab-diagnostics");
  const parts = [];
  if (d.status === "active") {
    parts.push("زمان فعال " + number.format(d.active_s) + " ثانیه", "بلندی فعال " + d.active_db + " dBFS");
    if (speech) parts.push("تغییر بهره " + d.gain_db + " dB", "بازهٔ حفظ‌شده " + d.start_s + " تا " + d.end_s + " ثانیه");
  } else {
    parts.push(d.status === "quiet" ? "صدای خیلی ضعیف" : "بخش فعال واضح پیدا نشد");
    if (speech) parts.push("صدای خام حفظ شد");
  }
  if (d.high_db !== null) parts.push("سهم انرژی بالای ۴ کیلوهرتز " + d.high_db + " dB");
  parts.push("نمونه‌های صفر " + percent.format(d.zero_fraction));
  line.textContent = parts.join(" · ");
  line.hidden = false;
}

function soundCard(title, pcm, models, color, spectrum) {
  const card = document.createElement("article");
  card.className = "panel";
  function add(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    card.append(node);
    return node;
  }
  add("h2", title);
  const x = new Int16Array(pcm);
  const canvas = add("canvas", "");
  canvas.setAttribute("aria-label", "شکل موج " + title);
  canvas.width = 960;
  canvas.height = 180;
  const ctx = canvas.getContext("2d");
  ctx.strokeStyle = color;
  ctx.beginPath();
  let sum = 0, peak = 0, clips = 0;
  for (let i=0; i<960; i++) {
    let lo = 0, hi = 0;
    for (let j=Math.floor(i*x.length/960); j<Math.floor((i+1)*x.length/960); j++) {
      const v = x[j]/32768;
      sum += v*v;
      peak = Math.max(peak, Math.abs(v));
      if (x[j] === 32767 || x[j] === -32768) clips++;
      lo = Math.min(lo,v);
      hi = Math.max(hi,v);
    }
    ctx.moveTo(i,89-hi*89);
    ctx.lineTo(i,91-lo*89);
  }
  ctx.stroke();
  const db = v => v ? (20*Math.log10(v)).toFixed(1) : "−∞";
  add("p", (x.length/MODEL_RATE).toFixed(2)+" s  ·  RMS "+db(Math.sqrt(sum/x.length))+
      "  ·  Peak "+db(peak)+" dBFS").dir = "ltr";
  add("small", number.format(clips)+" نمونه در حد نهایی دامنه").className = clips ? "bad" : "muted";
  const player = add("audio", "");
  player.controls = true;
  player.src = wavURL(pcm);
  player.onplay = () => document.querySelectorAll("audio").forEach(a => { if (a !== player) a.pause(); });
  const save = add("a", "ذخیرهٔ WAV");
  save.href = player.src;
  save.download = title === "صدای خام" ? "raw.wav" : "filtered.wav";
  save.className = "report-link";
  add("p", "طیف فرکانسی · از ۰ تا ۸ کیلوهرتز، زمان از چپ به راست").className = "muted";
  const plot = add("canvas", "");
  plot.setAttribute("aria-label", "طیف فرکانسی " + title);
  const pixels = atob(spectrum);
  plot.height = 64;
  plot.width = pixels.length / plot.height;
  const context = plot.getContext("2d");
  const img = context.createImageData(plot.width, plot.height);
  for (let i=0; i<pixels.length; i++) {
    const v = pixels.charCodeAt(i) / 255;
    img.data[4*i] = 15 + Math.max(0, v-.5)*480;
    img.data[4*i+1] = 35 + v*216;
    img.data[4*i+2] = 56 + 110*Math.sin(Math.PI*v);
    img.data[4*i+3] = 255;
  }
  context.putImageData(img, 0, 0);
  for (const key of keys) resultCard(card, key, models[key]);
  return card;
}
