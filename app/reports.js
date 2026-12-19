const filterLabels = {speech: "سطح گفتار", hp: "بالاگذر", trim: "کوتاه کردن سکوت", rms: "تنظیم بلندی"};
export const profileName = value => value.split("-").map(key => filterLabels[key]).join(" + ");

function add(parent, tag, text, className = "") {
  const item = document.createElement(tag);
  item.textContent = text;
  if (className) item.className = className;
  parent.append(item);
  return item;
}

function download(blob, filename) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

const sum = items => items.reduce((a,b) => a+b, 0);
const diagonal = m => sum(m.map((row,i) => row[i]));
const samples = m => sum(m.map(sum));
const pairErrors = (m,a,b) => m[a][b] + m[b][a];

function shading(i, j, count, total) {
  if (!count) return {bg: i === j ? "#e5f1ee" : "#f4f7f8", fg: "#849499"};
  const high = count * 2 >= total;
  if (i === j) return {bg: high ? "#006a62" : "#b4e7d8", fg: high ? "#ffffff" : "#104437"};
  return {bg: high ? "#b8334a" : "#ffd5d8", fg: high ? "#ffffff" : "#92263b"};
}

function saveImage(matrix, names, title, caption, file) {
  const canvas = document.createElement("canvas");
  const side = 60, left = 282, top = 315;
  canvas.width = left + names.length*side + 40;
  canvas.height = top + names.length*side + 76;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.fillStyle = "#143033";
  ctx.textAlign = "right";
  ctx.font = "bold 30px Vazir";
  ctx.fillText(title, canvas.width-42, 48);
  ctx.font = "19px Vazir";
  ctx.fillText(caption, canvas.width-42, 86);
  ctx.fillText("واقعی / پیش‌بینی", left-18, top-22);
  ctx.textBaseline = "middle";
  names.forEach((name, i) => {
    ctx.fillStyle = "#143033";
    ctx.textAlign = "right";
    ctx.fillText(name, left-16, top + (i+.5)*side);
    ctx.save();
    ctx.translate(left + (i+.5)*side, top-15);
    ctx.rotate(-Math.PI/2);
    ctx.textAlign = "left";
    ctx.fillText(name, 0, 0);
    ctx.restore();
    const total = sum(matrix[i]);
    matrix[i].forEach((count,j) => {
      const {bg,fg} = shading(i,j,count,total);
      ctx.fillStyle = bg;
      ctx.fillRect(left+j*side,top+i*side,side-3,side-3);
      ctx.fillStyle = fg;
      ctx.textAlign = "center";
      ctx.fillText(String(count), left+(j+.5)*side, top+(i+.5)*side, side-6);
    });
  });
  ctx.fillStyle = "#143033";
  ctx.textAlign = "right";
  ctx.fillText("سطرها فرمان واقعی و ستون‌ها پیش‌بینی مدل هستند. ستون آخر شامل رد فرمان هم می‌شود.", canvas.width-42, canvas.height-35);
  canvas.toBlob(blob => download(blob, file+".png"));
}

export function createReports({el, number, percent, commandName, request, keys}) {
  const dataset = el("dataset"), profile = el("profile");
  const localFields = ["source", "device", "participant"];
  const note = el("report-note"), matrices = el("matrices"), overview = el("report-summary");
  const exportLink = el("comparison-csv");
  const n = value => number.format(value);
  const fraction = (count, total) => total ? n(count) + " از " + n(total) + " · " + percent.format(count/total) : "—";
  let current, reference, serial = 0;
  for (const id of ["device", "participant"]) {
    const target = el("report-"+id);
    target.add(new Option("همه", ""));
    for (const opt of Array.from(el(id).options).slice(1)) target.add(new Option(opt.text, opt.value));
  }

  function personalMode(key) {
    return key === "temporal" && current.personal && dataset.value !== "reference";
  }
  function modelName(key) {
    return current.models[key].name + (personalMode(key) ? " · شخصی" : "");
  }

  function renderOverview(data, standard) {
    const wrap = add(overview, "div", "", "table-wrap");
    const table = add(wrap, "table", "");
    const head = table.createTHead().insertRow();
    const metrics = [
      ["تشخیص درست فرمان", m => fraction(diagonal(m) - m.at(-1).at(-1), samples(m) - sum(m.at(-1)))],
      ["رد درستِ بدون فرمان", m => fraction(m.at(-1).at(-1), sum(m.at(-1)))],
      ["کل درست‌ها", m => fraction(diagonal(m), samples(m))],
    ];
    if (standard) {
      metrics.push(["تغییر تعداد درست نسبت به پیش‌فرض روی همین صداها", (m,k) => {
        const diff = diagonal(m) - diagonal(standard[k]);
        return diff === 0 ? "بدون تغییر" : n(Math.abs(diff)) + (diff > 0 ? " بیشتر" : " کمتر");
      }]);
    }
    for (const [label,a,b] of [["Color / Power Doppler",9,10],["Increase / Decrease Depth",2,3],["Increase / Decrease Gain",4,5]]) {
      metrics.push(["جابه‌جایی " + label, m => {
        const total = sum(m[a])+sum(m[b]);
        return total ? n(pairErrors(m,a,b)) + " از " + n(total) : "—";
      }]);
    }
    add(head,"th","معیار");
    keys.forEach(k => add(head, "th", modelName(k)));
    const body = table.createTBody();
    for (const [title,value] of metrics) {
      const row = body.insertRow();
      add(row,"th",title);
      keys.forEach(k => add(row, "td", value(data[k],k)));
    }
  }

  function renderMatrix(key, matrix, caption, slug) {
    const names = current.labels.map(commandName);
    const model = {...current.models[key], name: modelName(key)};
    const section = add(matrices, "article", "", "panel");
    const header = add(section, "div", "", "history-heading");
    add(header, "h2", model.name);
    const actions = add(header, "div", "", "buttons");
    const file = "matrix-" + key + "-" + slug;
    add(actions, "button", "تصویر PNG", "secondary").onclick = () =>
      saveImage(matrix, names, model.name, caption, file);
    add(actions, "button", "جدول CSV", "secondary").onclick = () => {
      const rows = [["actual/predicted", ...current.labels],
                    ...matrix.map((row,i) => [current.labels[i], ...row])];
      download(new Blob(["\uFEFF"+rows.map(row => row.join(",")).join("\r\n")], {type:"text/csv;charset=utf-8"}), file+".csv");
    };
    add(section,"p",(personalMode(key) ? "تطبیق شخصی فعال است · آستانهٔ شبکه " : "آستانهٔ پذیرش ") +
      percent.format(model.threshold) +
      " · سطرها فرمان واقعی، ستون‌ها پیش‌بینی و اعداد تعداد نمونه‌اند. ستون آخر شامل رد فرمان هم می‌شود.", "muted");
    const wrap = add(section, "div", "", "table-wrap");
    wrap.dir = "ltr";
    const table = add(wrap, "table", "", "matrix");
    table.setAttribute("aria-label", "ماتریس خطای " + model.name);
    const head = table.createTHead().insertRow();
    add(head, "th", "واقعی / پیش‌بینی");
    for (const name of names) add(add(head, "th", ""), "span", name);
    const body = table.createTBody();
    const detail = add(section, "p", "برای دیدن جزئیات روی خانهٔ رنگی بزن.", "matrix-detail");
    detail.setAttribute("role", "status");
    matrix.forEach((row,i) => {
      const line = body.insertRow();
      add(line, "th", names[i]).scope = "row";
      const total = sum(row);
      row.forEach((count,j) => {
        const cell = line.insertCell();
        const {bg,fg} = shading(i,j,count,total);
        cell.style.backgroundColor = bg;
        cell.style.color = fg;
        if (!count) {
          cell.textContent = "·";
          cell.setAttribute("aria-label","صفر");
          return;
        }
        const label = "واقعی " + names[i] + "، پیش‌بینی " + names[j] + "، " + fraction(count,total);
        const button = add(cell,"button",n(count));
        button.title = label;
        button.setAttribute("aria-label",label);
        button.onclick = button.onfocus = () => { detail.textContent = label; };
      });
    });
  }

  async function refresh() {
    const token = ++serial;
    const isRef = dataset.value === "reference";
    const selected = profile.value;
    matrices.replaceChildren();
    overview.replaceChildren();
    exportLink.hidden = true;
    el("show-reference").hidden = true;
    note.textContent = "در حال خواندن نتایج…";
    let data, standard;
    const params = new URLSearchParams();
    const captions = [dataset.selectedOptions[0].text, profile.selectedOptions[0].text];
    try {
      if (isRef) {
        reference ??= await request("/api/reference");
        if (!reference) throw Error("نتیجهٔ مرجع برای این نسخه از وزن‌ها موجود نیست.");
        data = reference[selected];
        standard = selected === "raw" ? null : reference.raw;
      } else {
        for (const id of localFields) {
          const field = el("report-"+id);
          if (field.value) {
            params.set(id, field.value);
            captions.push((id === "participant" ? "نفر " : "") + field.selectedOptions[0].text);
          }
        }
        if (selected) params.set("profile", selected);
        const report = await request("/api/report?" + params);
        data = report.matrices;
        standard = report.standard;
      }
      if (token !== serial) return;
      const count = samples(data.baseline);
      if (!count) {
        el("show-reference").hidden = false;
        note.textContent = "آزمون مشترکی با این شرایط ثبت نشده. یک آزمون با فرمان واقعی انجام بده یا نمونه‌های مرجع پروژه را ببین.";
        return;
      }
      if (!isRef) {
        exportLink.href = "/api/comparison.csv?" + params;
        exportLink.hidden = false;
      }
      note.textContent = isRef ?
        "۱۱۲ فرمان و ۲۹ صدای بدون فرمان از ارزیابی پروژه. این نتایج از ضبط‌های لپ‌تاپ تو جدا هستند." :
        n(count) + " آزمون با برچسب واقعی و نتیجهٔ هر سه مدل. سوابق ناقص در محاسبه نمی‌آیند.";
      renderOverview(data, standard);
      const slug = isRef ? "reference-" + selected : "local-" + (selected || "standard") +
        localFields.map(id => params.has(id) ? "-"+params.get(id) : "").join("");
      for (const key of keys) renderMatrix(key, data[key], captions.join(" · "), slug);
    } catch (e) {
      if (token === serial) note.textContent = e.message;
    }
  }

  function configure(reset) {
    const isRef = dataset.value === "reference";
    for (const id of localFields) el("report-"+id).parentNode.hidden = isRef;
    const previous = profile.value;
    profile.replaceChildren(new Option(isRef ? "پیش‌فرض فایل (خام)" : "پیش‌فرض اپ", isRef ? "raw" : ""));
    const options = isRef ? ["hp","trim","hp-trim","rms","hp-rms","trim-rms","hp-trim-rms","speech"] : current.profiles;
    options.forEach(k => profile.add(new Option(profileName(k), k)));
    if (!reset && options.includes(previous)) profile.value = previous;
    refresh();
  }
  el("show-reference").onclick = () => {
    dataset.value = "reference";
    configure(true);
  };
  dataset.onchange = () => configure(true);
  profile.onchange = refresh;
  localFields.forEach(id => { el("report-"+id).onchange = refresh; });
  return {open(state) { current = state; configure(false); }};
}
