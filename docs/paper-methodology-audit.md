# OrbitQuant Paper Methodology Audit

Paper revision: arXiv 2607.02461v1.

This audit defines the method-conformance and claim boundaries for OrbitQuant.
Run `scripts/run_paper_methodology_checks.sh` to verify the independent
paper-equation oracle, implementation, model policies, artifact basis metadata,
and native settings. Native artifact proof is a checkpoint-readiness gate.
GenEval/VBench results are required only for claims that quote or reproduce
those scores, not for publishing the library or a checkpoint without such
claims.

Paper source:

- arXiv abstract: https://arxiv.org/abs/2607.02461
- arXiv HTML, version 1: https://arxiv.org/html/2607.02461v1
- arXiv PDF, version 1: https://arxiv.org/pdf/2607.02461v1

This document compares the paper methodology against the implementation in this
repository. Claims about paper reproduction, metrics, and kernel acceleration
are limited to the evidence recorded here.

## Verdict

The OrbitQuant method is implemented for the exact reference runtime. Algorithm
1 and Equations (2), (4)-(9) are checked against an independent test oracle that
does not call the production FWHT, rotation application, nearest-centroid,
low-bit unpack, activation quantization, or weight dequantization helpers. The
oracle covers W4A4, W3A3, W2A4, W2A3, and W4A6, including bias-free layers, zero
weight rows, zero activation tokens, BF16 row norms, and arbitrary leading token
dimensions.

This is an implementation-conformance claim, not an empirical reproduction
claim. The paper's GenEval and VBench tables are not reproduced by this gate.
FLUX.1-dev and CogVideoX-2B have encoded native settings and pinned layer
inventories, but no release evaluation. Reported paper scores, robustness across three rotation/sampling seeds,
and the paper's full model comparison require their original evaluation
protocols and remain unclaimed.

## Scope

Audited paper areas:

- Section 3.2: fixed Lloyd-Max codebook over the post-rotation coordinate
  marginal.
- Section 4.1: shared rotated normalized basis.
- Section 4.2: offline weight rotation, row norm storage, and direction
  quantization.
- Section 4.3: online activation normalization, rotation, quantization, and
  rescale.
- Section 4.4: randomized permuted block-Hadamard rotation.
- Section 4.5: data-agnostic codebook construction.
- Appendix B.1: native generation settings.
- Appendix B.2: quantized and skipped layer policy.
- Appendix C and Section 5.5 only where they affect release metric and runtime
  claims.

Status legend:

- `Pass`: current code and tests provide direct evidence.
- `Partial`: implementation exists, but release evidence is incomplete or the
  claim must be narrower.
- `Blocked for claim`: do not make the specific release claim until the listed
  evidence exists.

## Requirement Matrix

| Paper requirement | Current status | Evidence | Notes |
| --- | --- | --- | --- |
| No calibration data, prompt statistics, timestep ranges, or generated-image statistics are used to construct the quantizer. | Pass | `src/orbitquant/codebooks/lloyd_max.py`, `src/orbitquant/rotations/rpbh.py`, `src/orbitquant/functional.py`, `src/orbitquant/layers.py`, `tests/test_kernels.py`, `tests/test_orbit_linear.py`, `tests/test_artifact_writer.py` | Codebooks depend on `(dim, bits, algorithm_version)`. Rotations depend on `(dim, seed, block_size)`. Activations use only runtime token norms, and serialized layer/artifact state excludes activation calibration/range tensors. |
| One converged Lloyd-Max scalar codebook is built offline per input dimension and bit width. | Pass for codebook versions 2 and 3 | `get_codebook(dim, bits, algorithm_version)` in `src/orbitquant/codebooks/lloyd_max.py`; `tests/test_codebooks.py`; `tests/test_paper_reference_oracle.py`; `tests/test_artifact_writer.py` | Version 2 evaluates the exact beta marginal and iterates to the Lloyd-Max centroid condition. Version 3, the default for new artifacts, solves the same fixed point with Newton steps on its tridiagonal Jacobian from a Panter-Dite start; it agrees with version 2 within one float32 ulp where version 2 converges (tested at 2, 4 and 6 bits up to `d = 3072`) and also converges at 8 bits for `d >= 7680`, where version 2 does not. Version 2 stays frozen because artifact validation compares stored tables with the declared version. Independent numerical quadrature checks the centroid condition at 2, 3, 4, and 6 bits. Version 1 remains read-only compatibility for existing packed indices. Persistent cache keys include algorithm version, dimension, bits, checksum, and structural validation. |
| Lloyd-Max target distribution is the coordinate marginal of a random unit vector in dimension `d`. | Pass | `_coordinate_density()` in `src/orbitquant/codebooks/lloyd_max.py`; `tests/test_paper_reference_oracle.py` | The implementation uses the paper density up to normalization: `(1 - z^2)^((d - 3) / 2)` on `[-1, 1]`. The independent oracle integrates this density directly rather than calling the production incomplete-beta routines. |
| Quantization uses nearest fixed centroids, with no zero-point, learned scale, per-channel range, or timestep/prompt range. | Pass | `LloydMaxCodebook.quantize_indices()` and `quantize()` in `src/orbitquant/codebooks/lloyd_max.py`; `tests/test_paper_reference_oracle.py` | Production uses `torch.bucketize` against midpoint boundaries. The independent Algorithm 1 oracle uses exhaustive absolute-distance `argmin` and obtains the same weight indices and layer outputs. |
| RPBH uses uniform random permutation, Rademacher signs, per-block Walsh-Hadamard transform, and `1 / sqrt(block_size)` normalization. | Pass | `src/orbitquant/rotations/rpbh.py`, `src/orbitquant/rotations/fwht.py`, `tests/test_rpbh.py`, `tests/test_paper_reference_oracle.py` | The implementation applies permutation first, then signs, then block FWHT and normalization. The independent oracle constructs the dense matrix `P.T @ D @ H_block` from Equation (9) and checks the production transform and orthogonality. |
| RPBH stores compact permutation/sign metadata, not dense rotation matrices. | Pass | `src/orbitquant/rotations/rpbh.py`, `src/orbitquant/artifacts/writer.py` | Artifact rotation tensors are permutation, inverse permutation, signs, and normalization metadata. |
| Compact artifact sidecar files identify the exact runtime basis. | Pass | `src/orbitquant/artifacts/validator.py`, `tests/test_artifact_writer.py` | Validation checks shapes and semantics, then compares centroids and boundaries with the declared codebook version and compares permutation/sign tensors with the runtime RPBH draw. Checksums alone are not treated as sufficient evidence. |
| Default paper block-size policy is the largest power of two dividing the input dimension. | Pass | `RPBHRotation.__post_init__()` in `src/orbitquant/rotations/rpbh.py`; `tests/test_rpbh.py` | Degenerate dimensions warn and fall back to signs/permutation only. |
| Weight rotation is folded offline so activations and weights share the same basis. | Pass | `OrbitQuantLinear.from_linear()` in `src/orbitquant/layers.py`; `tests/test_rpbh.py`; `tests/test_paper_reference_oracle.py` | For PyTorch `linear(x, W, b)`, the code stores `W @ R` and computes `(x @ R) @ (W @ R).T + b`. The dense oracle independently verifies cancellation against the original linear layer. |
| No inverse rotation is used in runtime quantized forward. | Pass | `OrbitQuantLinear.forward()` in `src/orbitquant/layers.py` | Inverse rotation appears only in `_dequantize()` conversion back to ordinary linear modules. |
| Weight rows are split into row norm plus unit direction; row norm is BF16. | Pass | `OrbitQuantLinear.from_linear()` in `src/orbitquant/layers.py`; `tests/test_orbit_linear.py`; `tests/test_paper_reference_oracle.py` | The oracle computes norms from the independently rotated matrix and verifies the stored BF16 values. The epsilon guard is used only for division, so zero rows dequantize back to zero rows. |
| Weight direction coordinates are quantized with the Lloyd-Max codebook and packed into low-bit indices. | Pass | `src/orbitquant/layers.py`, `src/orbitquant/packing/bitpack.py`, `tests/test_bitpack.py`, `tests/test_kernels.py`, `tests/test_paper_reference_oracle.py` | Bit packing covers 2, 3, 4, and 6 bit paths. The paper oracle decodes the little-endian bitstream without the production packing module and verifies every index. |
| Runtime activations compute per-token norm `s`, normalize by `s + ε`, apply RPBH, nearest-centroid quantize, and rescale by the raw token norm `s`, with `ε = 1e-10` by default. | Pass | `src/orbitquant/config.py`, `src/orbitquant/functional.py`, `src/orbitquant/kernels/dispatch.py`, `src/orbitquant/kernels/triton_cuda.py`, `src/orbitquant/kernels/mps.py`, `tests/test_config.py`, `tests/test_kernels.py`, `tests/test_paper_reference_oracle.py` | The implementation normalizes before the orthogonal rotation, which is algebraically equivalent to the paper's rotate-then-normalize order. The independent oracle uses the paper's literal order. Arbitrary leading dimensions and zero tokens are covered, and manifests record the actual epsilon. |
| The only input-dependent runtime scalar is the per-token norm. | Pass | `src/orbitquant/functional.py`, `tests/test_kernels.py`, `tests/test_orbit_linear.py` | Codebook, rotation, centroids, boundaries, signs, and permutation are fixed after construction; persistent layer state is limited to packed weight indices, row norms, and optional bias. |
| AdaLN modulation projections use INT4 weight-only RTN with group size 64 and BF16 activations. | Pass for the paper-stated contract | `src/orbitquant/adaln.py`, `src/orbitquant/config.py`, `src/orbitquant/artifacts/manifest.py`, `tests/test_adaln_rtn.py`, `tests/test_paper_reference_oracle.py` | AdaLN wrappers do not call OrbitQuant activation rotation. The paper specifies bit width, group size, and activation dtype but not the signed-code endpoints or scale formula. The implementation uses per-group absmax/7, round-to-nearest, signed `[-8, 7]`, and BF16 scales; the independent test fixes this implementation contract. |
| Transformer-block linear projections are quantized through OrbitQuant. | Pass | `src/orbitquant/policies/generic_dit.py`, `src/orbitquant/linear_adapters.py`, `tests/test_target_policies.py`, `tests/test_universal_transformers.py` | Paper targets retain exact model policies. Unknown architectures use the universal policy over every registered linear-compatible module, subject to explicit boundary skips and user allowlists. |
| Embeddings, timestep MLPs, final projection/unpatchify heads, text encoders, VAE, scheduler, safety/image processors remain unquantized by default. | Pass for configured transformer components | `src/orbitquant/policies/generic_dit.py`, `tests/test_target_policies.py`; inventory summary below | Text encoders and VAE are outside the transformer component and are not passed into the default quantization helper. The 14 canonical transformer artifacts were cross-checked against this policy; future artifacts require the same validation. |
| Native settings match paper for FLUX.1-schnell, Z-Image-Turbo, and Wan 2.1-1.3B. | Pass for encoded settings | `src/orbitquant/eval/native_settings.py`, `README.md`, `src/orbitquant/artifacts/model_card.py` | Native artifact-readiness evidence is separate from release-grade metric tables. Full metric runs are required before metric-table or paper-reproduction claims. |
| FLUX.2 Klein is separated from paper-reproduction targets. | Pass | `src/orbitquant/eval/native_settings.py`, `src/orbitquant/artifacts/model_card.py` | It is treated as an additional target using paper-style native settings. |
| Runtime acceleration claims match implemented kernels. | Pass for the measured FLUX.2 Klein 9B W4A4 configuration; partial across other models | `src/orbitquant/kernels/dispatch.py`, `src/orbitquant/kernels/triton_cuda.py`, `src/orbitquant/kernels/mps.py`, `tests/test_kernels.py`, `tests/test_orbit_linear.py`, `docs/kernel-audit.md` | `auto_fused` keeps weights packed between forwards; where it decodes a transient dense weight, `docs/kernel-audit.md` says when. The CUDA INT8-surrogate fast path is an explicitly documented runtime approximation; exact Lloyd-Max centroid evaluation remains available through `dequant_bf16`. |
| Release-grade GenEval/VBench metrics are available for paper target claims. | Blocked for metric claims | `src/orbitquant/hub.py`, `src/orbitquant/eval/` | Missing metrics block only paper metric/reproduction claims. |

## Independent Reference Oracle

`tests/test_paper_reference_oracle.py` is intentionally separate from the
production mathematical helpers:

- Equation (9) is represented as a dense `P.T @ D @ H_block` matrix built with
  an independent Sylvester construction.
- Algorithm 1 rotates weights and activations with that dense matrix, assigns
  centroids by exhaustive distance, decodes packed weights with an independent
  little-endian bit reader, and evaluates the quantized linear layer directly.
- The exact reference runtime is checked at every paper bit profile used by the
  current image/video scope: W4A4, W3A3, W2A4, W2A3, and W4A6.
- Lloyd-Max centroids are checked against direct numerical quadrature of
  Equation (2), without the production incomplete-beta implementation.
- AdaLN group-64 weight-only RTN is checked independently, including BF16 scale
  storage and BF16 activation matmul.

CUDA, Triton, and Metal tests compare their outputs with the exact reference
runtime. Because that reference is independently tied to Algorithm 1, those
comparisons are no longer circular. Backend-specific tolerances and the CUDA
INT8-surrogate deviation remain governed by `docs/kernel-audit.md`.

## Model Policy Evidence

Paper-target policy coverage remains pattern-based and scoped to Diffusers
transformer components. The separate `universal` policy is structural: it
quantizes every registered linear-compatible module except embeddings,
timestep modules, task/output heads, and explicit skips. With
`target_policy_version=2` (the default for new quantizations) every policy also
classifies a linear by the class of its parent module: a child of
`AdaLayerNorm*`, `*NormZero*` or `*AdaNorm` is AdaLN INT4 RTN, and a child of a
timestep embedding, text projection or patch embedder stays BF16. This keeps
`norm1.linear`/`norm2.linear` of CogVideoX, HunyuanVideo, SD3 and PixArt
`adaln_single.linear` on the Appendix B.2 AdaLN path. Artifacts without the
field load as version 1, the name-token-only classification they were written
with. Built-in adapters cover
`torch.nn.Linear` and Hugging Face `Conv1D`; custom modules must register their
weight layout and feature attributes. Inventory summaries are derived from config-based
`orbitquant inspect-policy --suite ... --load-mode config --dtype bfloat16`
outputs. Raw inventory JSON is audit evidence, not package or model artifact
content.

Universal W2 (also every width below 2 bits) uses an automatic mixed-bit safety policy rather than presenting
untested architectures as uniform W2: boundary and out-of-block projections
use W4, separate interior Q/K projections remain W2, and other interior
projections use W3. This policy is recorded through per-module bit widths in
artifacts and applies consistently to post-load, prequantized, Transformers
streaming, and Diffusers streaming paths. The named paper-target policies keep
a W2 interior unless it is explicitly enabled; their boundary blocks use W4.
`recipe("w2a4", paper=True, target_policy="auto", lowbit_boundary_protection=0)`
is the paper's uniform W2.

| Model family | Quantized patterns | AdaLN/INT4 patterns | Default skips | Evidence |
| --- | --- | --- | --- | --- |
| FLUX.1 | Transformer block attention `to_q`, `to_k`, `to_v`, `to_out`, joint text projections `add_*`, `to_add_out`, FFN modules, single-block projections. | `norm1.linear`, `norm1_context.linear`, single-block `norm.linear`. | `time_text_embed`, embedders, `norm_out`, final `proj_out`, text encoders, VAE. | `src/orbitquant/policies/generic_dit.py`; `tests/test_target_policies.py` instantiates `FluxTransformer2DModel`. |
| FLUX.2 Klein | Double-stream attention, text-conditioning projections, FFN `linear_in` and `linear_out`, fused single-stream `to_qkv_mlp_proj`, `to_out`. | `double_stream_modulation_img`, `double_stream_modulation_txt`, `single_stream_modulation`. | `time_guidance_embed`, embedders, `norm_out`, final `proj_out`, text encoders, VAE. | `src/orbitquant/policies/generic_dit.py`; `tests/test_target_policies.py` instantiates `Flux2Transformer2DModel`. |
| Z-Image-Turbo | `noise_refiner`, `context_refiner`, and `layers` attention projections and FFN `w1`, `w2`, `w3`. | Refiner and main-layer `adaLN_modulation`. | `all_x_embedder`, `t_embedder`, `cap_embedder`, final layer and final AdaLN modulation. | `src/orbitquant/policies/generic_dit.py`; `tests/test_target_policies.py` instantiates `ZImageTransformer2DModel`. |
| Wan 2.1 | `blocks.*.attn1`, `blocks.*.attn2`, and `blocks.*.ffn` projections. | None expected for Wan 2.1-1.3B. | `condition_embedder`, time/text embedders, final `proj_out`, text encoder, VAE. | `src/orbitquant/policies/generic_dit.py`; `tests/test_target_policies.py` instantiates `WanTransformer3DModel`. |
| CogVideoX | `transformer_blocks.*.attn1` `to_q`, `to_k`, `to_v`, `to_out` and FFN `ff`. | `norm1.linear`, `norm2.linear` (`CogVideoXLayerNormZero`). | `patch_embed`, `time_embedding`, `norm_out`, final `proj_out`, text encoder, VAE. | `src/orbitquant/policies/generic_dit.py`; `tests/test_target_policies.py` instantiates `CogVideoXTransformer3DModel`. |
| HunyuanVideo | Double-stream attention, joint text projections `add_*`, `to_add_out`, FFN `ff`/`ff_context`, single-block `to_q`/`to_k`/`to_v`, `proj_mlp`, `proj_out`. | `norm1.linear`, `norm1_context.linear`, single-block `norm.linear`. | `context_embedder` token refiner, `time_text_embed`, `x_embedder`, `norm_out`, final `proj_out`. | `src/orbitquant/policies/generic_dit.py`; `tests/test_target_policies.py` instantiates `HunyuanVideoTransformer3DModel`. |

The universal integration suite additionally covers BERT, GPT-2 `Conv1D`,
Llama, T5 encoder-decoder, and ViT module inventories. It verifies quantize,
forward, `save_pretrained()`, and packed `from_pretrained()` restoration. This
is architecture compatibility evidence, not a quality claim for a particular
bit setting.

Inventory summary:

| Suite | Component class | Linear modules | OrbitQuant | AdaLN INT4 | BF16 skip |
| --- | --- | ---: | ---: | ---: | ---: |
| `flux2-native` | `Flux2Transformer2DModel` | 109 | 100 | 3 | 6 |
| `flux1-schnell-native` | `FluxTransformer2DModel` | 502 | 418 | 76 | 8 |
| `flux1-dev-native` | `FluxTransformer2DModel` | 504 | 418 | 76 | 10 |
| `z-image-native` | `ZImageTransformer2DModel` | 276 | 238 | 32 | 6 |
| `wan-native` | `WanTransformer3DModel` | 306 | 300 | 0 | 6 |
| `cogvideox-native` | `CogVideoXTransformer3DModel` | 245 | 180 | 60 | 5 |

Artifact validation compares manifest `quantized_modules`, `adaln_modules`, and
`skipped_modules` against the policy inventory. The paper gate pins exact
module-list hashes in addition to aggregate counts, so a count-preserving swap
from a paper projection to an unrelated module fails the gate.

## Options Outside The Paper Recipe

A non-paper value of these fields is a documented deviation recorded in the
artifact config (and in the manifest for `rotation_rounds`,
`activation_quantizer` and `weight_quantizer`). These three fields default to
`"auto"`, which deviates from the paper where it measured better; configs saved
without the field load the paper value, and `recipe(name, paper=True)` pins the
paper fields.

| Field | Paper value | Deviation |
| --- | --- | --- |
| `rotation_rounds` | `1` | Default `"auto"` (a second round where the paper block is below 512; on Z-Image-Turbo W4A4 it lowered LPIPS against BF16 from 0.438 to 0.348, better on 27 of 30 prompt/seed pairs); `2`/`"auto"` composes an independent RPBH (seed `rotation_seed + 0x9E3779B9`) in front of the paper rotation. The product is orthogonal, so Equations (4)-(8) hold in the composed basis; the first round is folded into the weights and applied to activations ahead of the paper round (on CUDA, inside the 8-bit absmax activation kernel). |
| `activation_quantizer` | `"lloyd_max"` | Default `"auto"`: `"absmax_int8"` at 8 bits, `"lloyd_max"` otherwise. `"absmax_int8"` replaces Equation (7)'s 8-bit codebook with per-token absmax INT8 of the rotated input. The artifact then carries no activation codebook. The version 2 generator (tolerance `1e-13`, `6 * 4**8` iterations) does not converge at 8 bits for `d = 7680`, `10240`; version 3 builds those tables, so paper-recipe A8 is available. |
| `weight_quantizer` | `"lloyd_max"` | Default `"auto"`: `"stq"` below 8 bits, `"lloyd_max"` at 8. `"stq"` replaces the nearest-centroid codes of the rotated weight directions with STQ trellis tiles of the same size and refits each BF16 row scale to the coded row. The rotation and the activation path do not change. |
| `adaln_scale` | not fixed by the paper | `"mse"` replaces the absmax/7 implementation contract with a per-group squared-error scale search. It minimises the weight error, not the AdaLN output error; on 2026-10-29 it raised the output error on 59 of 60 CogVideoX-2B AdaLN projections. |
| `output_gain_correction` | `False` | Divides the row norms of Equation (6) by the codebooks' retained energy `E<u,Q(u)>`. Stays off by default: on Z-Image-Turbo (30 prompt/seed pairs, 2026-10-29) it raised LPIPS against BF16 at W2A4 by 0.016 (95% interval +0.004 to +0.029) and lowered it at none of W4A4, W4A8, W3A3. |
| `outlier_channels` | empty | Keeps listed input channels out of Equations (7)-(8); this uses calibration forwards, so it is not data-agnostic. |
| `module_bits` | empty | Gives listed projections their own weight width in place of one `K` for the model. `orbitquant.calibration` derives it from calibration data, so it is not data-agnostic. |

## Native Setting Provenance

Paper-aligned generation settings are encoded in
`src/orbitquant/eval/native_settings.py`. These settings define native
artifact-readiness runs and the input generation scripts for later external
metrics; they do not by themselves claim GenEval or VBench scores.

| Target | Paper source | Encoded suite | Encoded setting | Claim boundary |
| --- | --- | --- | --- | --- |
| FLUX.1-schnell | Appendix B.1 generation settings; Section 5.1 and supplementary low-bit settings | `flux1-schnell-native` | 1024x1024, 4 steps, guidance 0.0, W4A4/W3A3/W2A4/W2A3 | Paper target; GenEval metrics required before reproduction-score claims. |
| FLUX.1-dev | Appendix B.1 generation settings; Section 5.1 and supplementary low-bit settings | `flux1-dev-native` | 1024x1024, 50 steps, guidance 3.5, W4A4/W3A3/W2A4/W2A3 | Paper target; GenEval metrics required before reproduction-score claims. The checkpoint is gated on Hugging Face, so the inventory gate needs an accepted license and token. |
| Z-Image-Turbo | Appendix B.1 generation settings; Section 5.1 and supplementary low-bit settings | `z-image-native` | 1024x1024, 10 steps, guidance 0.0, W4A4/W3A3/W2A4/W2A3 | Paper target; GenEval metrics required before reproduction-score claims. |
| Wan 2.1-1.3B | Appendix B.1 generation settings; Section 5.1 video bit settings | `wan-native` | 832x480, 81 frames, 50 steps, guidance 5.0, W4A6/W4A4 | Paper target; VBench metrics required before reproduction-score claims. |
| CogVideoX-2B | Appendix B.1 generation settings; Section 5.1 video bit settings | `cogvideox-native` | 720x480, 49 frames, 50 steps, guidance 6.0, W4A6/W4A4 | Paper target; VBench metrics required before reproduction-score claims. |
| FLUX.2 Klein | Additional non-paper target | `flux2-native` | 1024x1024, 4 steps, guidance 1.0, W4A4/W3A3/W2A4/W2A3 | Extra target using the same native-validation discipline; not a paper reproduction target. |

## Kernel And Runtime Evidence

| Backend | Status | Evidence | Claim boundary |
| --- | --- | --- | --- |
| CPU | Pass for native packed inference with the library of the platform wheels; reference fallback otherwise | `native-kernels/orbitquant-packed-matmul`, `src/orbitquant/kernels/dispatch.py`, `src/orbitquant/kernels/native_packed_matmul.py`, `src/orbitquant/functional.py`, `docs/kernel-audit.md` | Runtime ISA dispatch covers scalar, AVX2/FMA, AVX-512/BF16, and ARM64 NEON for exact packed activation, packed low-bit matmul, and packed INT4 group-64 AdaLN. Without the library, the CPU is the correctness reference baseline and keeps dense weights. |
| CUDA/native/Triton | Pass for optimized W4A4 and packed fallback | `native-kernels/orbitquant-packed-matmul`, `src/orbitquant/kernels/native_packed_matmul.py`, `src/orbitquant/kernels/triton_cuda.py`, `tests/test_native_packed_matmul.py`, `tests/test_kernels.py`, `tests/test_orbit_linear.py`, `docs/kernel-audit.md` | The selected W4A4 path fuses norm/RPBH/FWHT/codebook assignment to INT8 surrogate activations, decodes bounded W4 chunks, uses CUTLASS INT8 matmul, and applies a fused epilogue. Direct packed CUDA MMA and generic Triton packed matmul remain fallbacks. Without the CUDA library `auto_fused` may decode a transient dense weight per forward; `ORBITQUANT_STRICT_PACKED=1` forbids it. |
| MPS/Metal | Pass for native packed inference | `src/orbitquant/kernels/mps.py`, `src/orbitquant/kernels/dispatch.py`, `tests/test_kernels.py`, `tests/test_orbit_linear.py`, `docs/kernel-audit.md` | A fused Metal shader performs activation norm, RPBH/FWHT, codebook lookup, and rescale. The native shader performs packed matmul for generic leading dimensions, including short decode rows and partial matrix tiles, without full weight materialization. Offline Lloyd-Max weight and AdaLN quantization remain reference paths on MPS; the STQ search uses a Metal shader. |
| ROCm | Experimental source candidate; supported-hardware proof pending | `src/orbitquant/kernels/triton_cuda.py`, `src/orbitquant/kernels/dispatch.py`, `docs/kernel-audit.md` | The exact Triton pipeline is reused on HIP, explicit-only, never selected by `auto_fused`, and reports `experimental_unverified`. Do not claim verified ROCm optimization without evidence on supported AMD hardware. |
| XPU | Experimental source candidate; Intel hardware proof pending | `src/orbitquant/kernels/triton_cuda.py`, `src/orbitquant/kernels/dispatch.py`, `docs/kernel-audit.md` | The exact Triton pipeline is reused on `torch.xpu`, explicit-only, never selected by `auto_fused`, and reports `experimental_unverified`. Do not claim verified XPU optimization without evidence on real Intel GPU hardware. |

Backend status is canonically reported by
`orbitquant.kernels.dispatch.backend_capabilities()` and audited in
[`docs/kernel-audit.md`](kernel-audit.md).

## Acceleration Claim Boundary

- `runtime_mode="auto_fused"` is the default optimized policy. A fallback to a
  dense weight writes a warning with the reason. Explicit
  `runtime_mode="dequant_bf16"` remains the compatibility/debug reference path.
- The CUDA W4A4 tensor-core path retains the paper's packed nearest-centroid
  indices but approximates each fixed Lloyd-Max centroid with a symmetric INT8
  code and one scalar per codebook. Measured codebook relative RMSE is
  0.21-0.28% for the FLUX.2 dimensions. This extra approximation is not part of
  the paper equation and is never presented as the exact reference path.

## Native Eval And Claim Policy

Native artifact readiness is separate from full GenEval or VBench scoring.
Those runs prove metric-table claims. The required artifact-readiness evidence
is:

- Ten-prompt native-resolution BF16-vs-OrbitQuant comparison matrix for image
  artifacts, including dense composition, fine detail, artistic style, and
  Latin, Russian, Japanese, and Chinese typography stress cases.
- Same prompt and seed for BF16 and OrbitQuant.
- Native settings from `src/orbitquant/eval/native_settings.py`.
- Finite, nonblank output checks.
- Compact artifact validation, checksums, manifest, and load test.

Published comparison matrices and aggregate compact metrics are not enough to
reconstruct paired proof after the fact. `native_smoke` readiness requires a
proof block derived from raw local records before upload; recovered proof claims
from compact summaries are rejected by the HF artifact audit.

Full metric runs are required only before saying that an artifact reproduces
the paper's GenEval or VBench numbers.

Subset runs from 2026-10-29 (not full-benchmark reproductions). Their defaults
use Lloyd-Max weights; the present default is STQ:

- FLUX.1-dev, GenEval subset of 96 prompts (16 per task) x 2 seeds, official
  evaluator: BF16 0.615, W4A4 0.641 (paired difference +0.026, 95% interval
  -0.020 to +0.074). With Lloyd-Max weights the default W4A4 equals the paper
  W4A4 on FLUX because every block is at least 1024.
- CogVideoX-2B, 12 VBench prompts, eight custom-input dimensions: paper W4A6
  and default W4A6 (`rotation_rounds="auto"` adds a round at `d = 1920`)
  differ by less than the pair-to-pair spread on every dimension and on frame
  LPIPS against BF16; the default took 7% longer. W4A4 was not run.

Automatic coverage outside the paper models does not imply that W4A4 or another
profile preserves task quality. Real GPT-2 and DeiT checks confirm that loading,
rotation folding, quantization, execution, and serialization work, while their
low-bit outputs are substantially more sensitive than the validated diffusion
targets. OrbitQuant therefore requires per-model quality validation and does
not silently substitute a different quantization method.

## Deviations And Limitations

| Item | Status | Rationale |
| --- | --- | --- |
| Explicit `dequant_bf16` runtime uses dequantized BF16 matmul. | Accepted reference path | It is kept for compatibility and debugging. Do not claim it as low-bit fused inference. |
| Zero weight rows use an epsilon guard for direction quantization. | Accepted implementation guard | The paper defines weight directions as `w' / ||w'||` for nonzero rows. The implementation divides by `max(||w'||, ε)` only when choosing codebook indices, stores the raw BF16 row norm, and dequantizes zero rows back to exactly zero. |
| The optimized CUDA W4A4 path evaluates an INT8 surrogate of each Lloyd-Max codebook. | Documented runtime deviation | Packed nearest-centroid indices, row norms, token norms, and the artifact remain unchanged. The surrogate adds 0.21-0.28% codebook relative RMSE for the measured FLUX.2 dimensions. `dequant_bf16` evaluates the stored Lloyd-Max centroids directly and is the exact methodology reference. |
| Universal W2 defaults to mixed W2/W3/W4 module widths. | Accepted quality guard outside named paper policies | A 34-block Ideogram V4 Instant validation used W2 for 52 separate interior Q/K projections, W3 for 130 other interior projections, and W4 for 59 boundary/out-of-block projections. Ten paired 1024x1024 outputs with fixed prompts and seeds were stable. The artifact manifest records every override; named paper policies change only their boundary blocks by default. |
| Full-model speedup is configuration-specific. | Accepted claim boundary | FLUX.2 Klein 9B on L40S reached practical SDNQ hot-generation parity with lower memory. That result does not establish universal speedup for other models, shapes, GPUs, or offload policies. |
| The paper's block-size enumeration omits `h=256`, although its stated largest-power-of-two-divisor rule gives `h=256` for Z-Image `d=3840` and Wan `d=8960` projections. | Paper inconsistency | The implementation follows the formal rule. The selected target dimensions produce `h` in `{256, 512, 1024, 2048, 4096}`. |
| Published checkpoints use converged Lloyd-Max codebook version 2 and `activation_eps=1e-10`. | Pass | All 14 canonical FLUX.2 4B, FLUX.1-schnell, Z-Image-Turbo, and Wan2.1 manifests expose these values. The FLUX.2 Klein 9B comparison checkpoint records them in both quantized component configs. Legacy version 1 artifacts remain loadable but are no longer the published release checkpoints. |
| Full config-derived inventories are audit artifacts, not committed source files. | Accepted artifact hygiene choice | Inventory summaries are recorded above; raw JSON may remain unpublished to avoid turning the repository into an artifact store. |
| Release-grade GenEval/VBench metrics are required only for metric claims. | Accepted claim boundary | Missing full metrics block paper metric/reproduction claims only. |
| ROCm and XPU are experimental source candidates without supported-hardware proof. | Accepted claim boundary | Both reuse the exact Triton pipeline, stay explicit-only, and report `experimental_unverified`. Verified backend claims require correctness, memory, profiler, and performance evidence on supported AMD or Intel hardware. |

GenEval/VBench scores are not claimed without their corresponding external
metric runs. Any changed checkpoint must pass manifest, policy-inventory,
checksum, and native-output validation before publication.
