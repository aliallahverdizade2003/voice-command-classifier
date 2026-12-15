const el = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("fa-IR");
const percent = new Intl.NumberFormat("fa-IR", { style: "percent", maximumFractionDigits: 1 });
const clock = new Intl.DateTimeFormat("fa-IR", { dateStyle: "short", timeStyle: "short" });
let current;
let phase = "loading";
let recording;
let correction = false;
let selectedCommand = null;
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
  el("message").textContent = text;
  el("message").classList.toggle("error", error);
}

function setPhase(value) {
  phase = value;
  const button = el("record");
  button.disabled = !canRecord || (phase !== "ready" && phase !== "recording");
  for (const choice of el("command-choices").querySelectorAll("button")) {
    choice.disabled = !canRecord || phase !== "ready";
    choice.classList.toggle("selected", choice.value === selectedCommand);
  }
  button.textContent = phase === "recording" ? "پایان ضبط و تشخیص" :
    phase === "processing" ? "در حال تشخیص" : "شروع ضبط";
  for (const id of ["participant", "audio-file", "file-command", "file-submit"]) {
    el(id).disabled = phase !== "ready";
  }
  el("level").hidden = phase !== "recording";
  el("timer").hidden = phase !== "recording";
  document.querySelector(".control").classList.toggle("recording", phase === "recording");
}

function cells(row, value, style = "") {
  const cell = row.insertCell();
  cell.textContent = value;
  if (style) cell.className = style;
}

function render(data) {
  current = data;
  el("version").textContent = data.version === "source" ? data.model_id : data.version;
  el("total").textContent = number.format(data.stats.total);
  el("right").textContent = number.format(data.stats.correct);
  el("wrong").textContent = number.format(data.stats.incorrect);
  el("accuracy").textContent = data.stats.accuracy === null ? "—" : percent.format(data.stats.accuracy);
  el("study-controls").hidden = !data.comparison_available;
  el("history-table").replaceChildren();
  el("empty-history").hidden = data.history.length > 0;
  el("history-wrap").hidden = data.history.length === 0;
  for (const entry of data.history) {
    const row = el("history-table").insertRow();
    cells(row, clock.format(new Date(entry.time)));
    cells(row, commandName(entry.prediction.command));
    const paired = entry.prediction.comparison;
    cells(row, paired ? commandName(paired.command) : "—", paired ? (paired.correct ? "good" : "bad") : "");
    cells(row, entry.actual ? commandName(entry.actual) : "—");
    cells(row, entry.correct === null ? "در انتظار پاسخ" : entry.correct ? "درست" : "اشتباه",
      entry.correct === null ? "" : entry.correct ? "good" : "bad");
  }
  const last = data.pending || data.history[0];
  const output = el("prediction");
  output.textContent = last ? commandName(last.prediction.command) : "هنوز ضبطی ثبت نشده";
  output.dir = last?.prediction.command ? "ltr" : "rtl";
  const result = last?.prediction;
  el("confidence").textContent = result?.confidence != null
    ? (result.uncertain ? "اطمینان کافی نبود. گزینهٔ مدل " + commandName(result.candidate) + " · " :
      "اطمینان مدل ") + percent.format(result.confidence)
    : result?.reason === "quiet" ? "صدای ورودی خیلی کم بود." : "";
  const paired = result?.comparison;
  const pairedResult = el("paired-result");
  pairedResult.hidden = !paired;
  pairedResult.textContent = paired
    ? "مدل آزمایشی · " + commandName(paired.command) + " · " + (paired.correct ? "درست" : "اشتباه")
    : "";
  pairedResult.classList.toggle("good", Boolean(paired?.correct));
  pairedResult.classList.toggle("bad", Boolean(paired && !paired.correct));
  el("feedback").hidden = !data.pending;
  el("feedback-message").hidden = !last || Boolean(data.pending);
  const feedback = el("feedback-message");
  feedback.textContent = "";
  feedback.classList.toggle("good", last?.correct === 1);
  feedback.classList.toggle("bad", last?.correct === 0);
  if (last && !data.pending) {
    const verdict = last.correct ? "درست" : "اشتباه";
    feedback.textContent = last.mode === "targeted"
      ? "فرمان انتخاب‌شده " + commandName(last.actual) + " · نتیجه " + verdict
      : "بازخورد ثبت شد · " + verdict;
  }
  el("correction").hidden = !correction;
  el("feedback-buttons").hidden = correction;
  setPhase(data.pending ? "feedback" : "ready");
}

function closeRecorder(session) {
  clearInterval(session.clock);
  clearTimeout(session.limit);
  session.stream.getTracks().forEach((track) => track.stop());
  session.context.close().catch(() => {});
}

async function startRecording(expected = null) {
  if (phase !== "ready" || !canRecord) return;
  selectedCommand = expected;
  setPhase("starting");
  status("در انتظار دسترسی به میکروفون…");
  let stream, context;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, autoGainControl: false } });
    context = new AudioContext();
    await context.audioWorklet.addModule("/capture.js");
    const worklet = new AudioWorkletNode(context, "voice-command-recorder");
    const quiet = context.createGain();
    quiet.gain.value = 0;
    const mic = context.createMediaStreamSource(stream);
    mic.connect(worklet).connect(quiet).connect(context.destination);
    await context.resume();
    const session = { stream, context, worklet, mic, quiet, chunks: [], frames: 0,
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
        el("level").value = Math.min(1, peak * 2.4);
      };
    });
    recording = session;
    el("level").value = 0;
    el("timer").textContent = "00:00";
    session.clock = setInterval(() => {
      const elapsed = Math.floor((performance.now() - session.started) / 1000);
      el("timer").textContent = String(Math.floor(elapsed / 60)).padStart(2, "0") + ":" + String(elapsed % 60).padStart(2, "0");
    }, 250);
    session.limit = setTimeout(stopRecording, 59000);
    setPhase("recording");
    status(expected === "14_negative" ? "حرف عادی بزن یا صدای محیط را ضبط کن." :
      expected ? "حالا بگو " + commandName(expected) : "حالا فرمان را بگو.");
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    if (context) await context.close().catch(() => {});
    selectedCommand = null;
    setPhase("ready");
    status("میکروفون در دسترس نیست. اجازهٔ دسترسی آن را در مرورگر بررسی کن.", true);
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
    const next = await predictSamples(session.chunks, session.frames, session.context.sampleRate,
                                      session.expected, session.participant);
    selectedCommand = null;
    render(next);
    status(session.expected ? "نتیجهٔ تست خودکار ثبت شد." : "برای شروع آزمون بعدی، نتیجه را تأیید کن.");
  } catch (error) {
    selectedCommand = null;
    try { render(await request("/api/state")); } catch { setPhase("ready"); }
    status(error.message, true);
  } finally {
    closeRecorder(session);
  }
}

function predictSamples(chunks, frames, rate, expected, participant) {
  const pcm = new ArrayBuffer(frames * 2);
  const view = new DataView(pcm);
  let offset = 0;
  for (const chunk of chunks) {
    for (const sample of chunk) {
      const value = Math.max(-1, Math.min(1, sample));
      view.setInt16(offset, Math.round(value * (value < 0 ? 32768 : 32767)), true);
      offset += 2;
    }
  }
  const headers = { "Content-Type": "application/octet-stream", "X-Sample-Rate": String(rate) };
  if (expected) headers["X-Expected-Command"] = expected;
  if (expected && participant) headers["X-Study-Participant"] = participant;
  return request("/api/predict", { method: "POST", headers, body: pcm });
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
    const header = new DataView(await file.slice(0, 12).arrayBuffer());
    if (header.getUint32(0) !== 0x52494646 || header.getUint32(8) !== 0x57415645) {
      throw new Error("محتوای فایل باید WAV باشد. آن را با گزینهٔ WAV در ضبط‌کننده ذخیره کن.");
    }
    const rate = 16000;
    let decoded;
    try {
      decoded = await new OfflineAudioContext(1, 1, rate).decodeAudioData(await file.arrayBuffer());
    } catch {
      throw new Error("این فایل WAV باز نشد. در ضبط‌کننده WAV (lossless) را انتخاب کن.");
    }
    if (!decoded.length || decoded.length > 60 * rate) {
      throw new Error("مدت فایل باید بیشتر از صفر و حداکثر ۶۰ ثانیه باشد.");
    }
    const mono = new Float32Array(decoded.length);
    for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
      const samples = decoded.getChannelData(channel);
      for (let i = 0; i < mono.length; i++) mono[i] += samples[i] / decoded.numberOfChannels;
    }
    render(await predictSamples([mono], mono.length, rate, expected, participant));
    message.textContent = "نتیجهٔ فایل در تاریخچه و گزارش ثبت شد.";
  } catch (error) {
    try { render(await request("/api/state")); } catch { setPhase("ready"); }
    message.classList.add("error");
    message.textContent = error.message;
  }
}

async function sendFeedback(correct, actual = null) {
  if (!current?.pending || phase !== "feedback") return;
  setPhase("saving");
  for (const button of el("feedback").querySelectorAll("button")) button.disabled = true;
  try {
    const next = await request("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: current.pending.id, correct, actual }),
    });
    correction = false;
    render(next);
    status("برای آزمون بعدی آماده است.");
  } catch (error) {
    try { render(await request("/api/state")); } catch { setPhase("feedback"); }
    status(error.message, true);
  } finally {
    for (const button of el("feedback").querySelectorAll("button")) button.disabled = false;
  }
}

el("audio-file").addEventListener("change", () => {
  el("file-name").textContent = el("audio-file").files[0]?.name || "فایلی انتخاب نشده";
});
el("file-test").addEventListener("submit", testFile);
el("record").addEventListener("click", () => phase === "recording" ? stopRecording() : startRecording());
el("correct").addEventListener("click", () => sendFeedback(true));
el("incorrect").addEventListener("click", () => {
  correction = true;
  el("actual").value = "";
  render(current);
  el("actual").focus();
});
el("correction").addEventListener("submit", (event) => {
  event.preventDefault();
  sendFeedback(false, el("actual").value || null);
});
addEventListener("pagehide", () => { if (recording) closeRecorder(recording); });

try {
  const data = await request("/api/state");
  el("actual").append(new Option("انتخاب نشده", ""));
  for (const label of data.labels) {
    el("actual").append(new Option(commandName(label), label));
    el("file-command").append(new Option(commandName(label), label));
    if (label === "14_negative" && !data.comparison_available) continue;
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
  if (!canRecord) {
    status("این مرورگر از ضبط محلی پشتیبانی نمی‌کند. اپ را با Chrome یا Edge به‌روز باز کن.", true);
  }
} catch (error) {
  status(error.message, true);
}
