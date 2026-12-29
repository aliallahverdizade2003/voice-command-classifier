"use strict";
const $ = id => document.getElementById(id);
const fa = n => n.toLocaleString("fa-IR");
const percent = n => n == null ? "—" : fa(Math.round(n*100))+"٪";
const labels = new Map();
const translations = ["ثبت تصویر","ثبت کلیپ","افزایش عمق","کاهش عمق","افزایش گین","کاهش گین",
  "توقف تصویر","تغییر گین خودکار","راهنمای مرکزی","داپلر رنگی","پاور داپلر","بهبود نمایش سوزن","حالت B","حالت M"];
const defaults = {wake:92, command:70, timeout:5, chime:true, device:""};
let tab = "assistant", active = null, ready = false, settings = {...defaults};
try { Object.assign(settings,JSON.parse(localStorage.getItem("nova4"))); } catch {}
const mode = () => tab === "lab" ? $("mode").value : "assistant";

function message(text="") {
  $("error").hidden = !text;
  $("error").textContent = text;
}
async function request(path, init) {
  const response = await fetch("/api/"+path, init);
  const data = await response.json();
  if(!response.ok) throw Error(data.error);
  return data;
}
function configure(){
  for(const name of ["wake","command","timeout"]){
    $(name).value = settings[name];
    document.querySelector('output[for="'+name+'"]').textContent =
      fa(Number($(name).value)) + (name==="timeout" ? " ثانیه" : "٪");
  }
  $("chime").checked = settings.chime;
  $("device").value = settings.device;
  if($("device").selectedIndex<0) $("device").selectedIndex=0;
}
async function devices(){
  if(!navigator.mediaDevices) return;
  const list = await navigator.mediaDevices.enumerateDevices();
  $("device").length=1;
  for(const d of list.filter(d=>d.kind==="audioinput" && d.deviceId && d.deviceId!=="default")){
    $("device").add(new Option(d.label || "میکروفون "+fa($("device").length),d.deviceId));
  }
  configure();
}
function save(){
  configure();
  try {localStorage.setItem("nova4",JSON.stringify(settings));} catch {}
}
for(const name of Object.keys(defaults)) $(name).oninput = e => {
  settings[name] = name==="chime" ? e.target.checked : name==="device" ? e.target.value : +e.target.value;
  save();
};
$("defaults").onclick = () => {settings={...defaults};save();};

const wave = $("wave");
function draw(samples){
  const ratio = window.devicePixelRatio || 1;
  const w = wave.clientWidth, h = wave.clientHeight;
  wave.width=w*ratio; wave.height=h*ratio;
  const ctx=wave.getContext("2d");
  ctx.scale(ratio,ratio);
  ctx.strokeStyle="#68dfc6"; ctx.lineCap="round"; ctx.lineWidth=3;
  const n=Math.floor(w/7);
  for(let i=0;i<n;i++){
    let amplitude=0;
    if(samples){
      for(let j=Math.floor(i*samples.length/n);j<(i+1)*samples.length/n && j<samples.length;j++)
        amplitude=Math.max(amplitude,Math.abs(samples[j]));
    }
    const edge=Math.sin(i*Math.PI/n);
    const rest=samples ? 1 : 1+edge**3*(3+11*Math.cos(i*.47)**2);
    const r=Math.min(h*.46,rest+h*.8*Math.sqrt(amplitude));
    ctx.globalAlpha=.18+.8*edge;
    ctx.beginPath();ctx.moveTo(i*7+3,h/2-r);ctx.lineTo(i*7+3,h/2+r);ctx.stroke();
  }
}
new ResizeObserver(()=>draw()).observe(wave);

function reset(){
  $("events").replaceChildren();
  $("empty").hidden=false;
  $("clear").disabled=true;
  $("last").textContent=$("confidence").textContent="—";
  $("translation").textContent=$("fileStatus").textContent="";
  $("bar").value=0;
}
$("clear").onclick=reset;
function render(state="idle", remaining=null){
  const busy=!!active;
  $("start").disabled=!ready;
  $("openFile").disabled=$("mode").disabled=busy;
  $("monitor").classList.toggle("active",busy);
  $("start").querySelector("span").textContent=busy ? "توقف" : "شروع شنیدن";
  const views={
    idle:["متوقف","برای شروع آماده‌ام",mode()==="commands" ? "میکروفون را روشن کن و فرمان بده" : "میکروفون را روشن کن و بگو «Hey Nova»"],
    pending:["در حال آماده‌سازی","یک لحظه…",active?.file ? "در حال خواندن فایل صوتی" : "دسترسی به میکروفون را بررسی کن"],
    standby:["آماده‌باش","Hey Nova","برای بیدار کردن نوا، عبارت بالا را بگو"],
    listening:["فعال","گوش می‌دهم",mode()==="commands" ? "یک فرمان بگو" : "فرمان بعدی را بدون تکرار Hey Nova بگو"],
    speech:["فعال","در حال دریافت فرمان…","بین فرمان‌ها حدود یک ثانیه مکث کن"]
  };
  const [status,prompt,hint]=views[state];
  $("status").textContent=status;$("prompt").textContent=prompt;$("hint").textContent=hint;
  $("timer").textContent=remaining==null ? "—" : fa(remaining)+" ثانیه";
  if(!busy){draw();$("score").textContent="—";}
}
function chime(context){
  const tone=context.createOscillator(), gain=context.createGain(), t=context.currentTime;
  tone.frequency.value=880;
  gain.gain.setValueAtTime(0,t);
  gain.gain.linearRampToValueAtTime(.035,t+.008);
  gain.gain.linearRampToValueAtTime(0,t+.085);
  tone.connect(gain).connect(context.destination);
  tone.start(t);tone.stop(t+.09);
}
function record(e){
  const item=document.createElement("li"), body=document.createElement("div"),
        note=document.createElement("small"), time=document.createElement("time");
  item.className=e.kind;
  const label=labels.get(e.command);
  const titles={wake:"بیدارباش · Hey Nova",command:label,timeout:"بازگشت به آماده‌باش",
    rejected:"فرمان رد شد",miss:"بیدارباش تشخیص داده نشد"};
  const reasons={negative:"خارج از فرمان‌ها",quiet:"صدای ضعیف",too_long:"گفتار طولانی",low_confidence:"اطمینان کم"};
  body.textContent=titles[e.kind];
  note.textContent=[reasons[e.reason],e.confidence!=null && percent(e.confidence),
    tab==="lab" && e.route,tab==="lab" && e.ms!=null && "پردازش "+fa(e.ms)+" ms"].filter(Boolean).join(" · ");
  time.textContent=e.at.toFixed(2)+" s";
  body.append(note);item.append(body,time);$("events").prepend(item);
  if($("events").children.length>100) $("events").lastChild.remove();
  $("clear").disabled=false;$("empty").hidden=true;
  if(label){
    $("last").textContent=label;$("confidence").textContent=percent(e.confidence);
    $("bar").value=e.confidence;$("translation").textContent=translations[Number(e.command.slice(0,2))];
  }
}
function release(s){
  if(s.key) fetch("/api/stop",{method:"POST",headers:{"X-Session":s.key},keepalive:true}).catch(()=>{});
}
function stop(){
  const s=active;
  if(!s) return;
  active=null;
  if(s.node){s.node.port.onmessage=null;s.node.disconnect();}
  s.stream?.getTracks().forEach(t=>t.stop());
  s.context?.close().catch(()=>{});
  release(s);
  render();
}
function fail(s,e){
  if(s!==active) return;
  stop();
  message(({NotAllowedError:"دسترسی میکروفون را در مرورگر فعال کن.",NotFoundError:"میکروفون پیدا نشد.",
    NotReadableError:"دسترسی به میکروفون ممکن نیست.",EncodingError:"فایل صوتی قابل خواندن نیست.",
    OverconstrainedError:"میکروفون انتخاب‌شده در دسترس نیست."})[e.name] || e.message);
}
async function audio(s, samples){
  if(active!==s) return;
  const pcm=Int16Array.from(samples,v=>Math.max(-32768,Math.min(32767,Math.round(v*32768))));
  const res=await request("audio",{method:"POST",body:pcm,headers:{
    "Content-Type":"application/octet-stream","X-Session":s.key,"X-Sequence":String(s.seq)}});
  if(active!==s) return;
  s.seq=res.seq;
  for(const event of res.events){
    record(event);
    if(event.kind==="wake" && !s.file && settings.chime) chime(s.context);
  }
  render(res.state,res.remaining);
  $("score").textContent=percent(res.wake_score);
}
async function replay(s){
  if(s.file.size>24000000 || !/\.wav$/i.test(s.file.name)) throw Error("یک فایل WAV تا ۲۴ مگابایت انتخاب کن.");
  const decoder=new OfflineAudioContext(1,1,16000);
  const clip=await decoder.decodeAudioData(await s.file.arrayBuffer());
  if(clip.duration>60) throw Error("مدت فایل باید حداکثر ۶۰ ثانیه باشد.");
  const samples=new Float32Array(clip.length);
  for(let c=0;c<clip.numberOfChannels;c++){
    const channel=clip.getChannelData(c);
    for(let i=0;i<samples.length;i++) samples[i]+=channel[i]/clip.numberOfChannels;
  }
  for(let i=0;active===s && i<samples.length;i+=16000){
    const chunk=samples.subarray(i,i+16000);
    draw(chunk);
    $("fileStatus").textContent="بررسی فایل • "+percent(i/samples.length);
    await audio(s,chunk);
  }
  if(active!==s) return;
  await audio(s,new Float32Array(9920));
  if(active===s){
    $("fileStatus").textContent=s.file.name+" • "+($("events").children.length ? "پایان بررسی" : "رویدادی پیدا نشد");
    stop();
  }
}
async function listen(s){
  const stream=await navigator.mediaDevices.getUserMedia({audio:{
    deviceId:$("device").value ? {exact:$("device").value} : undefined,
    channelCount:1,echoCancellation:true,noiseSuppression:false,autoGainControl:false}});
  if(active!==s){stream.getTracks().forEach(t=>t.stop());return;}
  s.stream=stream;
  stream.getAudioTracks()[0].onended=()=>fail(s,Error("اتصال میکروفون قطع شد."));
  devices().catch(()=>{});
  const ctx=s.context;
  await ctx.audioWorklet.addModule("/capture.js");
  if(active!==s) return;
  s.node=new AudioWorkletNode(ctx,"voice-command-recorder");
  const sink=ctx.createGain();sink.gain.value=0;
  let queue=Promise.resolve(),pending=0;
  s.node.port.onmessage=({data})=>{
    if(active!==s || data.type!=="samples") return;
    if(++pending>10) return fail(s,Error("پردازش از صدا عقب افتاد. دوباره شروع کن."));
    draw(data.samples);
    queue=queue.then(()=>audio(s,data.samples)).catch(e=>fail(s,e)).finally(()=>pending--);
  };
  ctx.createMediaStreamSource(stream).connect(s.node).connect(sink).connect(ctx.destination);
  render(mode()==="commands" ? "listening" : "standby");
}
async function begin(file=null){
  if(active || !ready) return;
  const s=active={file,seq:0};
  message();reset();render("pending");
  try{
    if(!file){
      s.context=new AudioContext({sampleRate:16000});
      await s.context.resume();
      if(active!==s) return;
      if(s.context.sampleRate!==16000) throw Error("از مرورگر Edge یا Chrome استفاده کن.");
    }
    const info=await request("start",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({mode:mode(),wake:settings.wake/100,command:settings.command/100,timeout:settings.timeout})});
    s.key=info.key;
    if(s!==active) return release(s);
    if(file) await replay(s); else await listen(s);
  }catch(e){fail(s,e);}
}
$("start").onclick=()=>active ? stop() : begin();
$("openFile").onclick=()=>$("file").click();
$("file").onchange=()=>{
  const file=$("file").files[0];$("file").value="";
  if(file) begin(file);
};
$("mode").onchange=()=>{reset();render();};
for(const button of document.querySelectorAll("nav button")) button.onclick=()=>{
  if(tab===button.dataset.tab) return;
  stop();tab=button.dataset.tab;
  for(const b of document.querySelectorAll("nav button")) b.removeAttribute("aria-current");
  button.setAttribute("aria-current","page");
  $("settings").hidden=tab!=="settings";$("workspace").hidden=tab==="settings";$("lab").hidden=tab!=="lab";
  $("title").textContent=tab==="assistant" ? "دستیار صوتی نوا" : button.textContent;
  if(tab==="settings") devices().catch(()=>{});
  reset();render();message();
  $("fileStatus").textContent="فایل تا ۶۰ ثانیه یا ورودی زندهٔ میکروفون";
};
window.addEventListener("pagehide",stop);
configure();
devices().catch(()=>{});
request("info").then(info=>{
  for(const [i,key] of info.commands.entries()){
    const name=key.slice(3).split("_").map(w=>w[0].toUpperCase()+w.slice(1)).join(" ");
    labels.set(key,name);
    const box=document.createElement("div"),en=document.createElement("bdi");
    en.textContent=name;box.append(en,translations[i]);$("commands").append(box);
  }
  $("connection").textContent="پردازش محلی";
  defaults.wake=Math.round(info.wake_threshold*100);
  defaults.wakeId=info.wake_id;
  // Only reset a previous threshold when the underlying wake model changes.
  if(settings.wakeId!==info.wake_id){
    settings.wake=defaults.wake;
    settings.wakeId=info.wake_id;
    save();
  }
  const modelNames={mixed:"مدل ترکیبی",original:"مدل اولیه",custom:"وزن شخصی"};
  $("version").textContent="Hey Nova · "+modelNames[info.wake_model]+" · فرمان‌های V3.2";
  ready=true;render();
}).catch(()=>{message("ارتباط با سرور برقرار نشد. صفحه را دوباره باز کن.");$("connection").textContent="قطع ارتباط";});
