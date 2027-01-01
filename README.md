# spirv-oxide

![Rust · SPIR-V](https://img.shields.io/badge/Rust-SPIR--V-26675f?style=flat-square)

The alpha validates a short program of unsigned integer operations, emits SPIR-V 1.3 and runs it on Vulkan. The first example multiplies two arrays. The Rust MIR front end and Pliron bridge remain planned. See also [cuda-oxide](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide) for NVIDIA GPUs.

[Architecture](#architecture) · [Workspace](#workspace) · [License](#license)

<img src="docs/readme/workgroup.png" width="610" alt="Two input pairs give products 10 and 21. The 64 positions of the workgroup comprise two input lanes and 62 padding positions.">

The Vulkan example multiplies two pairs of unsigned integers in a single workgroup. Each row here represents eight consecutive lanes. [Figure source](docs/readme/workgroup.tex)

## Status: 0.1.0-alpha.1

The first executable domain is a bounded straight-line SSA program over
unsigned 32-bit words (modulo 2³²), with inputs A and B, literals, addition,
subtraction and multiplication. Programs are validated before emission.
The Vulkan host only accepts these validated programs, pads storage to whole
64-lane workgroups, checks device limits, synchronises shader writes before
host reads, and owns all transient resources. Arbitrary raw shaders, kernel
attributes, floating point, control flow, atomics, shared memory, PTX lowering
and Rust/MIR compilation are outside this release.

```rust
use dialect_spirv::{Kernel, Op};
let k = Kernel::new(vec![Op::A, Op::B, Op::Mul(0, 1)]).unwrap();
let result = spirv_host::dispatch(&k, &[2, 3], &[5, 7]).unwrap();
assert_eq!(result.values, vec![10, 21]);
```

```sh
cargo test --workspace --locked
mkdir qualification-final
cargo run --release --locked -p spirv-host --example validate -- qualification-final
for f in qualification-final/*.spv; do spirv-val --target-env vulkan1.1 "$f"; done
python3 certification/check_module.py qualification-final
```

The finite qualification suite uses independent structural translation checks,
Khronos SPIRV-Tools, actual Vulkan dispatch, and an optional
[Tarskian](https://github.com/alejandro-soto-franco/tarskian) widened-arithmetic
receipt (`certification/check_words.py`). The receipt checks finite modular
arithmetic outputs rather than claiming arbitrary compiler or driver correctness.
See the release qualification for tested devices and exact artifacts.

## Premise

The Rust GPU ecosystem today fragments along three axes:

| Tool | Approach | Target |
|---|---|---|
| `rust-gpu` (Embark / community) | forked rustc backend, direct emission | SPIR-V |
| `cuda-oxide` (NVIDIA Labs) | Rust → MIR → Pliron → LLVM → PTX | NVIDIA only |
| `CubeCL` | procedural macro DSL inside Rust | wgpu / CUDA / HIP |

The architectural goal is to share the MIR → Pliron front end and add a SPIR-V back end. The current bootstrap IR is intentionally small and independent; it provides an executable semantic contract before a larger shared dialect is attempted.

## Architecture

```
                              ┌──────────────────┐
                              │   user kernel    │ (regular Rust)
                              └────────┬─────────┘
                                       ▼
                              ┌──────────────────┐
                              │      MIR         │ (rustc)
                              └────────┬─────────┘
                                       ▼
                              ┌──────────────────┐
                              │   Pliron IR      │ (shared with cuda-oxide)
                              └────┬─────────┬───┘
                                   ▼         ▼
                            ┌──────────┐ ┌─────────────┐
                            │ LLVM→PTX │ │   SPIR-V    │
                            │ (cuda-   │ │ (spirv-     │
                            │  oxide)  │ │  oxide)     │
                            └──────────┘ └─────────────┘
                                   │         │
                                   ▼         ▼
                            ┌──────────┐ ┌─────────────┐
                            │  cuFFT,  │ │  VkFFT,     │
                            │  cudarc, │ │  ash,       │
                            │  cuda-   │ │  wgpu, ...  │
                            │  host    │ │             │
                            └──────────┘ └─────────────┘
```

This diagram describes the planned architecture. cuda-oxide implements its upper half; spirv-oxide currently implements only the restricted bootstrap described above. The two host runtimes diverge below that line:
`cuda-host` wraps cudarc; `spirv-host` wraps ash.

## Workspace

- `crates/spirv-device` · Checked launch geometry; planned device-side kernel, shared-memory and barrier interfaces.
- `crates/spirv-host` · Synchronous ash Vulkan host for the validated bootstrap kernel family.
- `crates/dialect-spirv` · Bootstrap typed SSA + SPIR-V emitter; planned Pliron bridge.
- `crates/rustc-codegen-spirv` · (planned) Forked rustc backend that lowers Pliron IR to SPIR-V via the SPIR-V dialect. Built separately because it needs `rustc-dev` and a custom toolchain.

## Relationship to existing projects

**cuda-oxide.** Architectural sibling. spirv-oxide is its own repo with
its own roadmap; the only formal coupling is that both projects pin the
same `pliron` rev so dialects can share IR semantics. Useful ideas may
move between the two via cherry-pick during development. See
`docs/relationship-to-cuda-oxide.md`.

**rust-gpu.** Likely to borrow from its SPIR-V emission layer where the
work overlaps. rust-gpu uses a direct rustc backend with no MLIR-style
middle; the novel piece in spirv-oxide is the Pliron-middle.
The codegen layer itself is the boring part.

**Plancherel.** [Plancherel](https://github.com/alejandro-soto-franco/plancherel)
ships a typed Rust GPU FFT trait over VkFFT (Vulkan) and cuFFT (CUDA).
A more complete spirv-oxide could eventually replace Plancherel's vendored VkFFT
C++ blob with SPIR-V kernels emitted from Rust, removing the FFI shim
entirely. v2.0 horizon, far from a near-term goal.

## License

Apache-2.0. See `LICENSE-APACHE`.

This project is an independent sibling to cuda-oxide. It shares the
Pliron dependency and architectural pattern. It has no code from
the NVIDIA-specific portions of cuda-oxide.

The alpha is distributed as a GitHub source release. The internal workspace
crates are not asserted to be registered on crates.io. The original
Pliron dependency pin remains a roadmap constraint, not a linked dependency
of the bootstrap emitter.
