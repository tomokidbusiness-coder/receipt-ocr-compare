const base = "https://cdn.jsdelivr.net/npm/@wllama/wllama@4.1.0/esm/";
const repo =
  "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/1cd86afb9a95c410a6038ab3b40d8b578c892266/";
export async function openQwen(status) {
  if (!(await navigator.gpu?.requestAdapter()))
    throw Error(
      "QwenにはWebGPU対応のPCが必要です。最新版Chromeでハードウェアアクセラレーションを有効にしてください。",
    );
  const { Wllama } = await import(base + "index.min.js");
  const model = new Wllama({ default: base + "wasm/wllama.wasm" });
  try {
    await model.loadModelFromUrl(
      {
        url: repo + "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        mmprojUrl: repo + "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
      },
      {
        n_ctx: 2048,
        n_threads: 1,
        n_batch: 512,
        progressCallback: ({ loaded, total }) =>
          status(
            "モデル取得中 " +
              Math.round(loaded / 1e6) +
              " / " +
              Math.round(total / 1e6) +
              " MB",
          ),
      },
    );
    return {
      close: () => model.exit(),
      async read(canvas, partial) {
        const ratio = Math.min(1, 832 / Math.max(canvas.width, canvas.height));
        const c = document.createElement("canvas");
        c.width = Math.max(1, canvas.width * ratio);
        c.height = Math.max(1, canvas.height * ratio);
        c.getContext("2d").drawImage(canvas, 0, 0, c.width, c.height);
        const data = await (
          await new Promise((r) => c.toBlob(r))
        ).arrayBuffer();
        const stream = await model.createChatCompletion({
          messages: [
            {
              role: "user",
              content: [
                { type: "image", data },
                {
                  type: "text",
                  text: "この領収書の全文を正確に文字起こししてください。見える文字だけを改行を保って出力し、説明や補足は書かないでください。",
                },
              ],
            },
          ],
          max_tokens: 1024,
          temperature: 0,
          stream: true,
        });
        let text = "";
        for await (const part of stream) {
          text += part.choices[0]?.delta?.content || "";
          partial(text);
        }
        return text;
      },
    };
  } catch (e) {
    await model.exit().catch(() => {});
    throw e;
  }
}
