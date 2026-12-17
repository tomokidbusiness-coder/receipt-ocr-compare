import { openQwen } from "./qwen.js";
const $ = (s) => document.querySelector(s),
  el = (t) => document.createElement(t);
const names = {
  ndl: "NDLOCR-Lite",
  paddle: "PP-OCRv6 Medium",
  qwen: "Qwen3-VL 4B",
};
const choices = () =>
  Array.from(
    document.querySelectorAll(".models input:checked"),
    (i) => i.value,
  );
const status = (s) => ($("#status").textContent = s);
const fail = (s) => ($("#errors").textContent += s + "\n");
let pages = [],
  busy = false;
const current = () => pages[$("#page").selectedIndex];
function lock(flag) {
  busy = flag;
  document
    .querySelectorAll(".models input,#file,#sample,#clear")
    .forEach((n) => (n.disabled = flag));
  $("#go").disabled = flag || !pages.length || !choices().length;
  $("#csv").disabled =
    flag || !pages.some((p) => Object.keys(p.results).length);
}
$(".models").onchange = () => lock(false);
function reset() {
  pages = [];
  $("#file").value = "";
  $("#filename").textContent = "またはここにドロップ　PDF / PNG / JPEG / WebP";
  $("#page").replaceChildren();
  $("#results").replaceChildren();
  $("#ref").value = "";
  $("#errors").textContent = "";
  $("canvas").width = 0;
  $("article").hidden = true;
  status("");
  lock(false);
}
$("#clear").onclick = reset;
$("#file").onchange = (e) => load(Array.from(e.target.files));
$("#drop").ondragover = (e) => e.preventDefault();
$("#drop").ondrop = (e) => {
  e.preventDefault();
  if (!busy) load(Array.from(e.dataTransfer.files));
};
$("#sample").onclick = () => load([]);
function page(name, width, height, factor) {
  if (pages.length >= 10) throw Error("一度に読み込めるのは10ページまでです。");
  const canvas = el("canvas"),
    k = Math.min(factor, 1800 / Math.max(width, height));
  canvas.width = Math.max(1, Math.ceil(k * width));
  canvas.height = Math.max(1, Math.ceil(k * height));
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  return { name, canvas, ctx, k, results: {}, ref: "" };
}
async function load(files) {
  reset();
  lock(true);
  status("画像を準備中…");
  try {
    if (!files.length) {
      const res = await fetch("../samples/01_喫茶こもれび.pdf");
      if (!res.ok) throw Error("サンプルを取得できませんでした。");
      files = [new File([await res.blob()], "喫茶こもれび.pdf")];
    }
    for (const f of files) {
      try {
        if (/\.pdf$/i.test(f.name)) {
          const base = "https://cdn.jsdelivr.net/npm/pdfjs-dist@5.4.624/";
          const pdf = await import(base + "build/pdf.min.mjs");
          pdf.GlobalWorkerOptions.workerSrc = base + "build/pdf.worker.min.mjs";
          const doc = await pdf.getDocument({
            data: new Uint8Array(await f.arrayBuffer()),
            cMapUrl: base + "cmaps/",
            cMapPacked: true,
            standardFontDataUrl: base + "standard_fonts/",
            isEvalSupported: false,
          }).promise;
          try {
            for (let i = 1; i <= doc.numPages; i++) {
              const pg = await doc.getPage(i),
                v = pg.getViewport({ scale: 1 });
              const p = page(f.name + " / " + i, v.width, v.height, 2.5);
              await pg.render({
                canvasContext: p.ctx,
                viewport: pg.getViewport({ scale: p.k }),
              }).promise;
              pages.push(p);
            }
          } finally {
            await doc.destroy();
          }
        } else {
          if (!/\.(jpe?g|png|webp)$/i.test(f.name))
            throw Error("未対応の形式です");
          const im = await createImageBitmap(f);
          try {
            const p = page(f.name, im.width, im.height, 1);
            p.ctx.drawImage(im, 0, 0, p.canvas.width, p.canvas.height);
            pages.push(p);
          } finally {
            im.close();
          }
        }
      } catch (e) {
        fail(f.name + "　" + e.message);
      }
      if (pages.length >= 10) {
        if (f !== files.at(-1))
          fail("10ページまで読み込みました。残りは分けて実行してください。");
        break;
      }
    }
    for (const p of pages) $("#page").add(new Option(p.name));
    if (pages.length) {
      $("#filename").textContent = pages.length + "ページを選択中";
      $("article").hidden = false;
      show();
    }
  } catch (e) {
    fail(e.message);
  } finally {
    status("");
    lock(false);
  }
}
function draw() {
  const p = current(),
    c = $("canvas"),
    g = c.getContext("2d");
  c.width = p.canvas.width;
  c.height = p.canvas.height;
  g.drawImage(p.canvas, 0, 0);
  g.strokeStyle = "#e32035";
  g.lineWidth = Math.max(2, c.width / 450);
  if ($("#boxes").checked)
    for (const b of p.results[p.selected]?.boxes || []) g.strokeRect(...b);
}
$("#boxes").onchange = draw;
$("#zoom").oninput = (e) => ($("canvas").style.width = e.target.value + "%");
$("#page").onchange = show;
function f1(ref, text) {
  const chars = (s) => [...s.normalize("NFKC").replace(/\s/g, "")];
  const gold = chars(ref),
    pred = chars(text),
    counts = new Map();
  if (!gold.length) return "";
  for (const c of gold) counts.set(c, (counts.get(c) || 0) + 1);
  let matched = 0;
  for (const c of pred)
    if (counts.get(c) > 0) {
      matched++;
      counts.set(c, counts.get(c) - 1);
    }
  return ((200 * matched) / (gold.length + pred.length)).toFixed(1) + "%";
}
function scores() {
  for (const [id, r] of Object.entries(current().results)) {
    const score = f1(current().ref, r.text);
    $("#score-" + id).textContent =
      r.seconds + "秒" + (score ? " · 文字F1 " + score : "");
  }
}
$("#ref").oninput = (e) => {
  current().ref = e.target.value;
  scores();
};
function show() {
  const p = current();
  draw();
  $("#ref").value = p.ref;
  const results = $("#results");
  results.textContent = Object.keys(p.results).length
    ? ""
    : "「比較を実行」で結果がここに表示されます。";
  for (const [id, r] of Object.entries(p.results)) {
    const card = el("div"),
      btn = el("button"),
      score = el("span"),
      area = el("textarea");
    card.className = "card" + (p.selected === id ? " active" : "");
    btn.textContent = names[id];
    score.id = "score-" + id;
    btn.onclick = () => {
      p.selected = id;
      show();
    };
    area.value = r.text;
    area.readOnly = true;
    area.placeholder = "文字を読み取れませんでした";
    area.setAttribute("aria-label", names[id] + "の認識結果");
    card.append(btn, score, area);
    results.append(card);
  }
  scores();
}
function workerReader(id, progress) {
  const worker = new Worker("./ocr.js", { type: "module" });
  function send(data) {
    return new Promise((resolve, reject) => {
      worker.onerror = (e) =>
        reject(Error(e.message || "モデルの読み込みに失敗しました"));
      worker.onmessage = ({ data: d }) => {
        if (d.message) progress(d.message);
        else if (d.error) reject(Error(d.error));
        else resolve(d);
      };
      worker.postMessage(data, data.img ? [data.img] : []);
    });
  }
  return {
    init: () => send({ id }),
    read: async (c) => send({ img: await createImageBitmap(c) }),
    close: () => worker.terminate(),
  };
}
$("#stop").onclick = () => {
  if (confirm("ページを再読み込みし、入力と結果を消去して中止しますか？"))
    location.reload();
};
$("#go").onclick = async () => {
  lock(true);
  $("#stop").hidden = false;
  $("#errors").textContent = "";
  for (const p of pages) {
    p.results = {};
    p.selected = null;
  }
  show();
  let done = 0;
  for (const id of choices()) {
    let reader,
      step = "";
    const progress = (msg) => status(names[id] + " " + step + " " + msg);
    try {
      progress("準備中…");
      reader =
        id === "qwen" ? await openQwen(progress) : workerReader(id, progress);
      await reader.init?.();
      for (const [i, p] of pages.entries()) {
        step = i + 1 + "/" + pages.length;
        progress("読み取り中…");
        try {
          const start = performance.now();
          const output = await reader.read(p.canvas, (t) =>
            progress("生成中 " + t.length + "文字"),
          );
          p.results[id] = {
            ...(typeof output === "string" ? { text: output } : output),
            seconds: ((performance.now() - start) / 1000).toFixed(1),
          };
          p.selected ??= id;
          done++;
          if (p === current()) show();
        } catch (e) {
          fail(names[id] + " " + p.name + "　" + e.message);
        }
      }
    } catch (e) {
      fail(
        names[id] +
          "　" +
          (/quota|space available/i.test(String(e))
            ? "保存容量が不足しています。端末の空き容量を確保し、通常のウィンドウでお試しください。"
            : e.message || String(e)),
      );
    } finally {
      try {
        await reader?.close();
      } catch {}
    }
  }
  lock(false);
  $("#stop").hidden = true;
  status(done + "件の結果を表示しました");
};
$("#csv").onclick = () => {
  const rows = [
    ["ファイル・ページ", "モデル", "OCR秒", "文字F1", "文字起こし"],
  ];
  for (const p of pages)
    for (const [id, r] of Object.entries(p.results))
      rows.push([p.name, names[id], r.seconds, f1(p.ref, r.text), r.text]);
  const quote = (s) =>
    '"' + (/^[\s]*[=+@-]/.test(s) ? "'" : "") + s.replaceAll('"', '""') + '"';
  const a = el("a");
  a.download = "ocr.csv";
  a.href = URL.createObjectURL(
    new Blob(
      ["\ufeff" + rows.map((r) => r.map(quote).join(",")).join("\r\n")],
      { type: "text/csv" },
    ),
  );
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};
