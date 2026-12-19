// Batch evaluation sends unlabelled PCM. Only explicit enrollment sends reference labels.
const paired = new Set(["02", "03", "04", "05", "09", "10"]);
const negative = "14_negative";
const normalise = text => text.toLowerCase().replace(/[_-]+/g, " ").trim().replace(/\s+/g," ")
  .replace(/[۰-۹]/g, c => String("۰۱۲۳۴۵۶۷۸۹".indexOf(c)));

function parseFile(file, labels) {
  if (!/\.wav$/i.test(file.name) || file.size < 12 || file.size > 64*1024*1024) return null;
  const name = normalise(file.name.slice(0,-4)).replace(/\s*\((\d+)\)$/, " $1");
  const parts = name.match(/^(.+?)\s+(\d{1,4})$/);
  const title = parts ? parts[1] : name;
  const actual = ["صدای محیط", "محیط", "بدون فرمان", "ambient", "noise", "negative"].includes(title)
    ? negative : labels.find(label => normalise(label.slice(3)) === title);
  return actual ? {file, actual, repeat: parts ? Number(parts[2]) : null} : null;
}

// Constrained dynamic time warping of two MFCC sequences, with rolling rows for memory.
function distance(a,b) {
  const m = a.length, n = b.length;
  let previous = new Float64Array(n+1).fill(Infinity);
  let current = new Float64Array(n+1);
  previous[0] = 0;
  for (let i=1; i<=m; i++) {
    current.fill(Infinity);
    const start = Math.max(1, Math.round(n*(i/m-.28)));
    const end = Math.min(n, Math.round(n*(i/m+.28)));
    for (let j=start; j<=end; j++) {
      let cost = 0;
      for (let k=0;k<a[i-1].length;k++) cost += (a[i-1][k]-b[j-1][k])**2;
      current[j] = Math.sqrt(cost) + Math.min(previous[j],current[j-1],previous[j-1]);
    }
    [current,previous] = [previous,current];
  }
  return previous[n]/Math.max(m,n);
}

function repeatability(rows) {
  const examples = rows.filter(r => r.actual !== negative);
  const names = new Set(examples.map(r => r.actual));
  if (names.size < 2 || examples.some(r => !r.frames || r.repeat == null)) return null;
  // Require a rectangular design, so every held-out round has the same candidate classes.
  const repetitions = new Set(examples.map(r => r.repeat));
  const unique = new Set(examples.map(r => r.actual + "/" + r.repeat));
  if (repetitions.size < 2 || unique.size !== examples.length ||
      unique.size !== names.size * repetitions.size) return null;
  const signatures = new Set(examples.map(r => JSON.stringify(r.frames)));
  if (signatures.size !== examples.length) return null;
  for (const test of examples) {
    let best = Infinity;
    for (const ref of examples) {
      if (ref.repeat === test.repeat) continue;
      const d = distance(test.frames, ref.frames);
      if (d < best) {
        best = d;
        test.nearest = ref.actual;
      }
    }
  }
  return {correct: examples.filter(r => r.nearest === r.actual).length,
          total: examples.length, count: names.size};
}

function add(parent, tag, text, style="") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = style;
  parent.append(node);
  return node;
}

function table(parent, header) {
  const t = add(add(parent,"div","","table-wrap"),"table","");
  const row = t.createTHead().insertRow();
  for (const column of header) add(row,"th",column);
  return t.createTBody();
}

export function createBatch({el, commandName, decision, keys, number, request, setPhase,
                             models, labels, decodeWav, selectedFilters, profileName, pauseAudio, render}) {
  const input = el("batch-files"), note = el("batch-note"), result = el("batch-result");
  const compare = el("compare-repeats"), run = el("batch-run"), save = el("batch-download");
  const count = (hits, total) => total ? number.format(hits) + " از " + number.format(total) : "—";
  const output = (row, side, key) => row[side][key].command || negative;
  let list = [], csv = "";
  const enroll = el("voice-enroll"), remove = el("voice-clear"), message = el("voice-note");

  function updateProfile(profile) {
    const score = el("voice-score");
    score.hidden = remove.hidden = !profile;
    el("personal-active").hidden = !profile;
    score.textContent = profile ? "فعال برای " + number.format(profile.commands) +
      " فرمان · آزمون با کنار گذاشتن هر نوبت از نمونه‌ها · عمومی " + count(profile.original, profile.count) +
      " درست، شخصی " + count(profile.matched, profile.count) + " درست، " + number.format(profile.wrong) +
      " اشتباه و " + number.format(profile.rejected) +
      " رد. این نتیجه برای همان گوینده است. حالا با صدایی تازه در تب آزمون امتحان کن." : "";
  }

  async function customize(clearProfile) {
    pauseAudio();
    setPhase("processing");
    message.classList.remove("error");
    message.textContent = clearProfile ? "در حال حذف…" : "در حال مقایسهٔ نوبت‌های ضبط…";
    try {
      const examples = [];
      if (!clearProfile) {
        const eligible = list.filter(entry => paired.has(entry.actual.slice(0, 2)));
        if (eligible.length < 6 || eligible.length > 30 || eligible.some(r => !r.repeat)) {
          throw Error("۶ تا ۳۰ نمونهٔ شماره‌دار از فرمان‌های جفتی انتخاب کن.");
        }
        for (const {file, actual, repeat} of eligible) {
          const pcm = new Uint8Array(await decodeWav(file));
          if (!pcm.length || pcm.length > 6*32000) throw Error("هر نمونه باید حداکثر ۶ ثانیه باشد.");
          let binary = "";
          for (let i=0; i<pcm.length; i+=8192) {
            binary += String.fromCharCode(...pcm.subarray(i, i+8192));
          }
          examples.push({label: actual, repeat, audio: btoa(binary)});
        }
      }
      const state = await request("/api/personal", {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify(clearProfile ? {clear:true} : {examples})
      });
      render(state);
      message.textContent = clearProfile ? "نمونه‌ها حذف شدند و مدل سوم به حالت عمومی برگشت." :
        number.format(examples.length) + " نمونهٔ فرمان‌های جفتی در حافظهٔ موقت فعال شد.";
    } catch (e) {
      message.textContent = e.message;
      message.classList.add("error");
    } finally {
      setPhase("ready");
    }
  }
  enroll.onclick = () => customize(false);
  remove.onclick = () => customize(true);


  function invalidate() {
    csv = "";
    save.hidden = true;
    result.replaceChildren();
    if (list.length) {
      const mode = selectedFilters();
      note.textContent = number.format(list.length) + " فایل آماده است. پردازش انتخابی · " +
        (mode ? profileName(mode) : "بدون فیلتر");
    }
  }
  function clear() {
    list = [];
    input.value = "";
    run.disabled = enroll.disabled = true;
    message.textContent = "";
    el("batch-clear").hidden = true;
    note.textContent = "برای مقایسه یا شخصی‌سازی، فایل‌ها را انتخاب کن.";
    invalidate();
  }
  input.onchange = () => {
    const files = Array.from(input.files);
    clear();
    if (!files.length) return;
    if (files.length > 60) {
      note.textContent = "در هر نوبت تا ۶۰ فایل انتخاب کن.";
      return;
    }
    list = files.map(f => parseFile(f, labels())).filter(Boolean);
    invalidate();
    run.disabled = enroll.disabled = !list.length;
    el("batch-clear").hidden = !list.length;
    if (files.length > list.length) {
      const skipped = number.format(files.length-list.length) + " فایل با نام یا حجم نامعتبر کنار گذاشته شد.";
      note.textContent = list.length ? note.textContent + " " + skipped : skipped;
    }
  };
  el("batch-pick").onclick = () => input.click();
  compare.onchange = invalidate;
  el("batch-clear").onclick = clear;
  save.onclick = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(["\uFEFF"+csv], {type:"text/csv;charset=utf-8"}));
    a.download = "voice-batch.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  };

  function show(rows, profile, templates) {
    const positive = rows.filter(r => r.actual !== negative);
    const ambient = rows.filter(r => r.actual === negative);
    const summary = table(result, ["مدل", "درست قبل", "درست بعد", "اشتباه قبل", "اشتباه بعد", "رد محیط قبل / بعد"]);
    for (const key of keys) {
      const tr = summary.insertRow();
      const hits = side => positive.filter(r => output(r,side,key) === r.actual).length;
      const wrong = side => positive.filter(r => ![negative,r.actual].includes(output(r,side,key))).length;
      const quiet = side => ambient.filter(r => output(r,side,key) === negative).length;
      add(tr, "th", models()[key].name);
      for (const fn of [hits, wrong]) for (const side of ["before","after"]) {
        add(tr, "td", count(fn(side), positive.length));
      }
      add(tr,"td",ambient.length ? [quiet("before"),quiet("after")].map(v=>number.format(v)).join(" / ") : "—");
    }
    add(result,"p","اشتباه یعنی پذیرش یک فرمان دیگر. موارد باقی‌مانده رد شده‌اند.", "muted");
    if (templates) {
      const check = repeatability(rows);
      add(result,"p",check ?
        "شباهت تکرارها · " + count(check.correct,check.total) + " درست بین " + number.format(check.count) +
        " فرمان. هر نوبت با نوبت‌های دیگرِ صدای خام مقایسه شده. این سنجهٔ جداگانه گزینهٔ رد ندارد و دقت شبکه نیست." :
        "برای بررسی شباهت، از دست‌کم دو فرمان، تکرارهای شماره‌دار یکسان، متمایز و حداکثر ۶ ثانیه‌ای انتخاب کن.", "muted");
    }
    const detail = add(result,"details","");
    add(detail, "summary", "نتیجهٔ تک‌تک فایل‌ها");
    const body = table(detail, ["فرمان واقعی", ...keys.map(k => models()[k].name)]);
    const lines = [["actual","repeat","profile","rms_dbfs","peak_dbfs","active_s","active_dbfs","high_band_db",
                    "zero_fraction","processed_rms_dbfs","processed_peak_dbfs","nearest_other_round",
                    ...["before","after"].flatMap(side=>keys.flatMap(k=>
                      ["decision","candidate","confidence","reason"].map(f=>side+"_"+k+"_"+f)))]];
    for (const row of rows) {
      const tr = body.insertRow(), d = row.diagnostics;
      add(tr,"th",commandName(row.actual) + (row.repeat == null ? "" : " · "+number.format(row.repeat)));
      for (const k of keys) {
        const cell = tr.insertCell();
        for (const side of ["before","after"]) {
          add(cell,"small",(side === "before" ? "قبل · " : "بعد · ") + decision(row[side][k]),
              output(row,side,k) === row.actual ? "good" : "bad");
        }
      }
      lines.push([row.actual,row.repeat,profile || "raw",row.levels.rms,row.levels.peak,d.active_s,d.active_db,
                  d.high_db,d.zero_fraction,row.processed_levels.rms,row.processed_levels.peak,row.nearest,
                  ...["before","after"].flatMap(side=>keys.flatMap(k=>
                    [output(row,side,k),row[side][k].candidate,row[side][k].confidence,row[side][k].reason]))]);
    }
    csv = lines.map(line=>line.join(",")).join("\r\n");
    save.hidden = false;
  }

  run.onclick = async () => {
    if (!list.length) return;
    const templates = compare.checked, profile = selectedFilters();
    if (templates && list.length > 30) {
      note.textContent = "برای مقایسهٔ تکرارها حداکثر ۳۰ فایل انتخاب کن.";
      return;
    }
    pauseAudio();
    invalidate();
    setPhase("processing");
    const rows = [];
    try {
      for (const {file, actual, repeat} of list) {
        note.textContent = "در حال تحلیل " + count(rows.length+1, list.length);
        const pcm = await decodeWav(file);
        if (!pcm.byteLength || pcm.byteLength%2 || pcm.byteLength>60*32000) {
          throw Error("هر WAV باید حداکثر ۶۰ ثانیه باشد.");
        }
        const data = await request("/api/batch",{method:"POST",body:pcm,headers:{
          "Content-Type":"application/octet-stream","X-Filters":profile.replaceAll("-"," "),
          "X-Compare-Repeats":templates && actual !== negative ? "1" : "0"
        }});
        rows.push({actual,repeat,...data});
      }
      show(rows, profile, templates);
      note.textContent = number.format(rows.length) + " فایل بررسی شد · " + (profile ? profileName(profile) : "بدون فیلتر");
    } catch (e) {
      note.textContent = "آزمون کامل نشد. " + e.message;
    } finally {
      setPhase("ready");
    }
  };
  return {invalidate, clear, updateProfile, hasFiles: () => list.length > 0};
}
