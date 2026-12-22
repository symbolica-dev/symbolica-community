import assert from "node:assert/strict";

const allowedExports = new Set([
  "PyInit_core",
  "__wasm_call_ctors",
  "__wasm_apply_data_relocs",
]);
// Rust retains these inventory registration globals even with an explicit
// function export list. Accept Rust's legacy and v0 symbol mangling, keeping
// the crate/module paths and constructor name restricted in both formats.
const inventoryConstructors = [
  /^_ZN(?:9symbolica(?:14transcendental|5state)|19symbolica_integrate|6idenso|6spenso9shadowing|17feynkit_generator)1_6__CTOR17h[0-9a-f]{16}E$/,
  /^_RNvNv(?:Cs[0-9A-Za-z]+_(?:6idenso|19symbolica_integrate|17feynkit_generator)|NtCs[0-9A-Za-z]+_(?:6spenso9shadowing|9symbolica(?:14transcendental|5state)))1__6___CTOR$/,
  // Symbolica's projections and HPL modules register their own built-ins.
  /^_ZN9symbolica14transcendental(?:11projections|16harmonic_polylog(?:12endpoint_one)?)1_6__CTOR17h[0-9a-f]{16}E$/,
  /^_RNvNvNtNtCs[0-9A-Za-z]+_9symbolica14transcendental(?:11projections|16harmonic_polylog)1__6___CTOR$/,
  /^_RNvNvNtNtNtCs[0-9A-Za-z]+_9symbolica14transcendental16harmonic_polylog12endpoint_one1__6___CTOR$/,
  /^_RNvNv(?:Cs[0-9A-Za-z]+_13feynkit_graph|NtCs[0-9A-Za-z]+_11feynkit_cff7symbols)1__6___CTOR$/,
  /^_RNvNv(?:Nt)*Cs[0-9A-Za-z]+_11hyperbolica(?:7symbols|6python)[0-9A-Za-z_]*1__6___CTOR$/,
  /^_ZN11hyperbolica7symbols1_6__CTOR17h[0-9a-f]{16}E$/,
  /^_RNvNvNtCs[0-9A-Za-z]+_18feynkit_kinematics7symbols1__6___CTOR$/,
  // FeynKit links the Linnet bindings even when Python interop is disabled.
  /^_RNvNvNtCs[0-9A-Za-z]+_9linnet_py(?:3dot|5graph|8topology|9streaming)s[0-9A-Za-z]*_1__6___CTOR$/,
  /^_RNvNvNtNtCs[0-9A-Za-z]+_9linnet_py5graph(?:10algorithm|8generate)s[0-9A-Za-z]*_1__6___CTOR$/,
  /^_RNvNvNtNtNtCs[0-9A-Za-z]+_9linnet_py5graph8generate(?:5view|7report|9callback)s[0-9A-Za-z]*_1__6___CTOR$/,
  // multiple-pymethods registers Python method blocks through inventory.
  // Only accept constructor globals from the known binding namespaces.
  // Rust v0 inserts an extra separator before `_rustred`'s leading underscore.
  /^_RNvNv(?:Nt)*Cs[0-9A-Za-z]+_(?:10feynkit_py|15rustred_feynkit|8__?rustred|17fastsecdec_python|7spynso3|16linnet_render_py|20oneloopreduce_python|16symbolica_amflow6python|8numerica7domains5float6python|9symbolica3api6python)[0-9A-Za-z_]*1__6___CTOR$/,
];

export function assertWasmExports(exports) {
  assert(exports.some(({ name }) => name === "PyInit_core"), "Missing Python module entry point");
  assert.deepEqual(
    exports.filter(({ name, kind }) =>
      !allowedExports.has(name) && !(kind === "global" && inventoryConstructors.some(pattern => pattern.test(name))),
    ),
    [],
    "Unexpected public WebAssembly exports",
  );
}
