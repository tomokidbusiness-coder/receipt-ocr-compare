const ortRoot = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/";
const ndlRoot =
  "https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/339d8e458774f8f63b833135df16ccae500eb04a/src/model/";
const paddleRoot = "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_";
const models = {
  ndl: [
    ndlRoot + "deim-s-1024x1024-261124.onnx",
    ndlRoot + "parseq-ndl-24x384-50-tiny-278epoch-261124.onnx",
  ],
  paddle: [
    paddleRoot +
      "det_onnx/resolve/61323801669c338b7891481ec7bac61ce31b576a/inference.onnx",
    paddleRoot +
      "rec_onnx/resolve/50c7eacafc52fa7bcf4194e8cd08e46f8558504b/inference.onnx",
  ],
};
let ort, det, rec, dict, ndl;
const status = (message) => postMessage({ message });
async function session(url, label) {
  status(label + "を取得中");
  const cache = await caches.open("receipt-onnx-v1").catch(() => null);
  let res = await cache?.match(url);
  if (!res) {
    res = await fetch(url);
    if (!res.ok)
      throw Error(label + "の取得に失敗しました (HTTP " + res.status + ")");
    if (cache) await cache.put(url, res.clone()).catch(() => {});
  }
  return ort.InferenceSession.create(await res.arrayBuffer(), {
    executionProviders: ["wasm"],
  });
}
async function init(id) {
  ndl = id === "ndl";
  ort = await import(ortRoot + "ort.wasm.bundle.min.mjs");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = ortRoot;
  dict = await (await fetch("./" + id + ".json")).json();
  det = await session(models[id][0], "検出モデル");
  rec = await session(models[id][1], "認識モデル");
}
// Convert a region to planar float input. Vertical lines read from top to bottom.
function tensor(
  img,
  [x, y, w, h],
  W,
  H,
  detection,
  drawWidth = W,
  drawHeight = H,
) {
  const g = new OffscreenCanvas(W, H).getContext("2d");
  g.fillStyle = detection ? "black" : "#808080";
  g.fillRect(0, 0, W, H);
  g.imageSmoothingQuality = "high";
  if (!detection && h > w * (ndl ? 0.8 : 1.5)) {
    g.translate(0, H);
    g.rotate(-Math.PI / 2);
    g.drawImage(img, x, y, w, h, 0, 0, H, drawWidth);
  } else g.drawImage(img, x, y, w, h, 0, 0, drawWidth, drawHeight);
  const data = g.getImageData(0, 0, W, H).data,
    n = W * H,
    f = new Float32Array(n * 3);
  for (let c = 0; c < 3; c++) {
    const mean = detection ? [0.485, 0.456, 0.406][c] : 0.5,
      std = detection ? [0.229, 0.224, 0.225][c] : 0.5;
    const channel = ndl && detection ? c : 2 - c;
    for (let i = 0; i < n; i++)
      f[n * c + i] = (data[i * 4 + channel] / 255 - mean) / std;
  }
  return new ort.Tensor("float32", f, [1, 3, H, W]);
}
function clip(x, y, r, b, img) {
  x = Math.max(0, x);
  y = Math.max(0, y);
  return [x, y, Math.min(img.width, r) - x, Math.min(img.height, b) - y];
}
async function ndlBoxes(img) {
  const { width: w, height: h } = img,
    k = Math.max(w, h) / 800;
  const out = await det.run({
    [det.inputNames[0]]: tensor(
      img,
      [0, 0, w, h],
      800,
      800,
      true,
      w / k,
      h / k,
    ),
    [det.inputNames[1]]: new ort.Tensor(
      "int64",
      BigInt64Array.of(800n, 800n),
      [1, 2],
    ),
  });
  const [labels, boxes, scores] = det.outputNames.map((n) => out[n].data);
  const found = [];
  for (let i = 0; i < scores.length; i++) {
    if (scores[i] < 0.25 || ![2, 3, 4, 5, 6, 17].includes(Number(labels[i])))
      continue;
    const b = clip(...boxes.slice(i * 4, i * 4 + 4).map((v) => v * k), img);
    if (!found.some((a) => overlap(a, b) > 0.72)) found.push(b);
  }
  return found;
}
function overlap([x, y, w, h], [a, b, c, d]) {
  return (
    (Math.max(0, Math.min(x + w, a + c) - Math.max(x, a)) *
      Math.max(0, Math.min(y + h, b + d) - Math.max(y, b))) /
    Math.min(w * h, c * d)
  );
}
// Connected components of the DB probability map, expanded to recover line margins.
async function paddleBoxes(img) {
  const { width: w, height: h } = img,
    k = 960 / Math.max(w, h),
    size = (n) => Math.max(32, Math.round((n * k) / 32) * 32);
  const out = await det.run({
    [det.inputNames[0]]: tensor(img, [0, 0, w, h], size(w), size(h), true),
  });
  const {
    data: p,
    dims: [, , H, W],
  } = out[det.outputNames[0]];
  const boxes = [],
    queue = new Int32Array(W * H);
  for (let i = 0; i < p.length; i++) {
    if (p[i] < 0.3) continue;
    let l = i % W,
      r = l,
      t = Math.floor(i / W),
      b = t,
      count = 1,
      sum = p[i];
    queue[0] = i;
    p[i] = 0;
    for (let j = 0; j < count; j++) {
      const idx = queue[j],
        x = idx % W,
        y = Math.floor(idx / W);
      l = Math.min(x, l);
      r = Math.max(x, r);
      t = Math.min(y, t);
      b = Math.max(y, b);
      for (let v = Math.max(0, y - 1); v <= Math.min(H - 1, y + 1); v++)
        for (let u = Math.max(0, x - 1); u <= Math.min(W - 1, x + 1); u++) {
          const next = v * W + u;
          if (p[next] > 0.3) {
            sum += p[next];
            p[next] = 0;
            queue[count++] = next;
          }
        }
    }
    if (count < 12 || sum / count < 0.52 || Math.min(r - l, b - t) < 2)
      continue;
    const pad = (0.78 * (r - l) * (b - t)) / (r - l + b - t);
    boxes.push(
      clip(
        ((l - pad) * w) / W,
        ((t - pad) * h) / H,
        ((r + 1 + pad) * w) / W,
        ((b + 1 + pad) * h) / H,
        img,
      ),
    );
  }
  return boxes;
}
async function line(img, box) {
  const [, , w, h] = box,
    draw = ndl
      ? 384
      : Math.min(1600, Math.ceil(48 * (h > w * 1.5 ? h / w : w / h)));
  const input = tensor(
    img,
    box,
    ndl ? 384 : Math.max(320, 32 * Math.ceil(draw / 32)),
    ndl ? 24 : 48,
    false,
    draw,
  );
  const out = await rec.run({ [rec.inputNames[0]]: input });
  const {
    data,
    dims: [, steps, n],
  } = out[rec.outputNames[0]];
  if (n !== dict.length) throw Error("文字辞書とモデルが一致しません");
  let text = "",
    last = -1;
  for (let i = 0; i < steps; i++) {
    const pos = i * n;
    let best = 0;
    for (let j = 1; j < n; j++) if (data[pos + j] > data[pos + best]) best = j;
    if (ndl && best === 0) break;
    if (ndl || best !== last) text += dict[best];
    last = best;
  }
  return text.trim();
}
onmessage = async ({ data: { id, img } }) => {
  try {
    if (id) {
      await init(id);
      postMessage({ ready: true });
      return;
    }
    status("文字の位置を検出中");
    const boxes = (await (ndl ? ndlBoxes(img) : paddleBoxes(img))).filter(
      (b) => b[2] > 2 && b[3] > 2,
    );
    const vertical = boxes.filter((b) => b[3] > b[2]).length > boxes.length / 2;
    boxes.sort(([x, y, w, h], [a, b, c, d]) =>
      vertical
        ? a - x
        : Math.abs(y - b) < 0.45 * Math.min(h, d)
          ? x - a
          : y - b,
    );
    const lines = [];
    for (const box of boxes) {
      status("読み取り中 " + (lines.length + 1) + " / " + boxes.length + " 行");
      lines.push(await line(img, box));
    }
    postMessage({ text: lines.filter(Boolean).join("\n"), boxes });
  } catch (e) {
    postMessage({ error: String(e.message || e) });
  } finally {
    img?.close();
  }
};
