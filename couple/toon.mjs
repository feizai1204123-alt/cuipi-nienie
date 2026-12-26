// DCT-Net portrait inference, local LiteRT.js CPU build. See toon/LICENSE.txt.
import {loadLiteRt, loadAndCompile, Tensor} from './toon/core.js';
const file = name => new URL('./toon/' + name, import.meta.url).href;
let runtime, model, queue = Promise.resolve();
async function initialize() {
  runtime ??= loadLiteRt(file('litert_wasm_compat_internal.js'))
    .catch(error => { runtime = undefined; throw error; });
  const [, response] = await Promise.all([runtime, fetch(file('toon3d.tflite'))]);
  if (!response.ok) throw new Error('卡通模型加载失败 (' + response.status + ')');
  return loadAndCompile(new Uint8Array(await response.arrayBuffer()), {accelerator:'wasm'});
}
async function run(input) {
  model ??= initialize().catch(error => { model = undefined; throw error; });
  const engine = await model;
  // This particular conversion has no batch dimension and takes BGR 0..255.
  const x = new Tensor(input, [288, 288, 3]);
  let out;
  try {
    out = await engine.run(x);
    const pixels = out[0].toTypedArray();
    if (!(pixels instanceof Uint8Array) || pixels.length !== input.length)
      throw new Error('卡通模型返回的图像格式异常');
    return pixels.slice();
  } finally {
    if (out) for (const tensor of out) tensor.delete();
    x.delete();
  }
}
export async function cartoon(input) {
  if (!(input instanceof Float32Array) || input.length !== 288*288*3)
    throw new TypeError('卡通模型需要 288 × 288 的 BGR 图像');
  const pending = queue.then(() => run(input));
  queue = pending.catch(() => {});
  return pending;
}
