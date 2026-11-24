// The network under onnxruntime-web. `ort` is the module (Node imports 'onnxruntime-web', the page its own copy), `bytes` the
// .onnx file. Returns runNetwork(Float32Array(6)) -> Float32Array(80), contract v2: input "observation", output "actions".
export async function loadNetwork(ort, bytes) {
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  return async (x) => {
    const out = await session.run({ observation: new ort.Tensor('float32', x, [1, x.length]) });
    return out.actions.data;
  };
}
