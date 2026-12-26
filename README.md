# OrbitQuant

OrbitQuant is a calibration-free post-training quantizer for transformer linear
projections. It implements the method from
[OrbitQuant: Data-Agnostic Quantization for Image and Video Diffusion Transformers](https://arxiv.org/abs/2607.02461)
and exposes it through Hugging Face Transformers, Diffusers, and a direct
PyTorch API.

The implementation is clean-room and Apache-2.0 licensed.

## Features

- Automatic coverage of registered linear-compatible modules in transformer
  backbones, independent of model class or modality.
- Built-in support for `torch.nn.Linear` and Hugging Face `Conv1D` projections.
- Public adapters for custom `F.linear`-equivalent module types and transposed
  weight layouts.
- RPBH rotation, STQ trellis codes for weights of 1 to less than 8 bits in steps of 1/8 bit, exact
  unit-sphere Lloyd-Max codebooks, and online activation quantization without calibration data.
- Model-specific policies for paper-sensitive AdaLN and output-layer handling.
- Optional GPTQ rounding (`orbitquant.gptq`): calibrated codes in the same codebook and
  artifact format, for models that lose too much without calibration.
- Measured defaults on top of the paper recipe: a second RPBH round where the paper's
  Hadamard block is narrower than 512, per-token absmax INT8 activations at 8 bits, and STQ
  weights below 8 bits;
  `recipe(name, paper=True)` restores the paper fields. Opt-in knobs: MSE-fitted AdaLN
  scales, a Lloyd-Max gain correction, and BF16 side columns for massive activation
  channels (see [Quality options](#quality-options)).
- Compact `safetensors` artifacts and Hugging Face `save_pretrained()` /
  `from_pretrained()` integration.
- Inference from the packed weights on NVIDIA GPUs, Apple GPUs and CPUs: with the compiled
  kernels a layer keeps no dense copy of its weight between calls.
- Fused transformer checkpoints for Krea 2, FLUX.2, Ideogram 4, Qwen-Image 2.1,
  MiniMax-H3, MiniMax-H3-Image, Boogu-Image, FLUX.3 Klein, MOSS-Image, Fibo 2.0,
  Vimoo 1.0, Kandinsky ImageSR 2.0 and Kandinsky 6.0 VSR 2.0
  (`orbitquant.fused`): each block runs
  grouped INT8 GEMMs with norm/modulation prologues and SwiGLU/gated-residual
  epilogues plus an INT8 attention kernel, and the checkpoint stores only the
  fused groups.
- `torch.compile(fullgraph=True)` support: quantized forwards run behind a
  registered custom op with a fake implementation, so compiled models match
  eager output exactly. The forward is also CUDA-Graph-capturable;
  `torch.compile(mode="reduce-overhead")` removes the per-launch overhead that
  dominates small decode batches.

Embeddings, timestep modules, task heads, and common final projections are
kept in source precision by default. Every automatic decision is available as
a machine-readable inventory before quantization.

## INT8 output heads (opt-in)

Output heads stay in source precision by default. For memory-bound decode the head can be
the largest per-token read (a 150k-row BF16 vocabulary head is 0.6 GB per step), so
OrbitQuant also offers an explicit per-row INT8 head:

```python
from orbitquant import quantize_output_heads

quantize_output_heads(model, names=("lm_head",))   # in-place Int8RowLinear replacement
```

`Int8RowLinear` stores per-row absmax INT8 weights plus FP32 scales (2x smaller than BF16),
and quantizes activations per token at forward time. On CUDA it serves 1 to 8 rows of BF16 input
with the native `matmul_int8_rows` DP4A kernel and everything else with `torch._int_mm`. On other
devices each call multiplies with a temporary FP32 copy of the weight. All paths share the epilogue
`float(sum) * (x_scale * w_scale)`, so results are identical across them. Head quantization
changes logits at the INT8 rounding level (~0.4% relative); measure sampled outputs before
adopting it for a model.

## GPTQ rounding (opt-in calibration)

Plain OrbitQuant codes every rotated weight without data. Some models lose too much this way.
`orbitquant.gptq` keeps the codebook, rotation, bit width and packed layout, and chooses the
codes against the Hessian `X^T X` of each projection's rotated calibration inputs: each rounding
error is compensated in the columns not yet rounded. STQ tiles are searched 16 columns at a time
and their row scales are refit to the result. Lloyd-Max codes are rounded one column at a time
(largest Hessian diagonal first) and keep the row norm as their scale. The result is an ordinary
OrbitQuant artifact that loads and runs through every runtime path unchanged.

```python
from orbitquant import quantize_model
from orbitquant.gptq import HessianCollector, load_rounded_codes, round_groups

groups = [["blocks.0.attn.q", "blocks.0.attn.k", "blocks.0.attn.v"], ["blocks.0.attn.o"]]
with HessianCollector(model, groups, config) as hessians:  # BF16 model on the GPU
    for batch in calibration:
        model(**batch)
codes = round_groups(model, groups, hessians, config)
quantize_model(model, config)
load_rounded_codes(model, codes)
```

- Projections in one group read the same input and share one Hessian.
- `update_state_dict(state, codes, config)` rewrites the tensors of an existing artifact's state
  dict; `config` is the config of that artifact.
- For a large model, collect and round a few blocks at a time. Groups of the same shape round
  together on the GPU (`batch`, `memory_budget`). `sequential=True` writes the rounded weights
  back, so later blocks are calibrated on rounded inputs.
- Hessians and updates run in full FP32 (TF32 is disabled inside). A Hessian that does not
  factorize gets 10x more damping, up to six times; `RoundedCodes.damping` reports the value
  used, and `rtn_error` / `gptq_error` report the Hessian-weighted output error of the codes
  chosen without data and of GPTQ rounding.
- `sweeps=1` searches the STQ tiles once more, given the errors of all other columns. A sweep takes
  about as long as the first pass.
- An expert of a mixture-of-experts layer that the router seldom chose reads fewer tokens than it
  has input columns. `hessians.shrink(names, tokens)` blends the Hessians of such projections with
  their mean, as if each had read `tokens` more tokens of it.

On four MLP blocks of Qwen3-0.6B (weights only), the KL divergence from the original model was:

| Weights | No calibration | Calibrated |
| --- | ---: | ---: |
| STQ, 2 bits | 0.123 | 0.042 |
| Lloyd-Max, 2 bits | 0.189 | 0.073 |
| STQ, 4 bits | 0.010 | 0.004 |
| Lloyd-Max, 4 bits | 0.020 | 0.007 |

This run rotated both sides of each weight with a Hadamard transform instead of RPBH.

On the MOSS-Image 4-bit transformer with Lloyd-Max weights, calibrated on 10 prompts at 12 sampling
steps, the mean LPIPS of 8 generated images against BF16 fell from 0.371 (nearest rounding) to
0.209; 6-bit nearest rounding gives 0.166.

### A whole model in order

`round_blocks` runs these steps over a stack of blocks. Every projection is calibrated on what the
already rounded ones before it produce, and fitted to the output of the original block for the same
input. It then also makes up for the part of their error that its own input reveals:

```python
from orbitquant.calibration import round_blocks

blocks = [f"model.layers.{i}" for i in range(model.config.num_hidden_layers)]
stages = [
    ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    ["self_attn.o_proj"],
    ["mlp.gate_proj", "mlp.up_proj"],
    ["mlp.down_proj"],
]
codes = round_blocks(model, blocks, stages, batches, config)
quantize_model(model, config)
load_rounded_codes(model, codes)
```

- `stages` are the projections of one block in the order in which it runs them. The result has the
  size and the format of any other artifact.
- The projections of one stage need one width. The [protection of 2-bit
  models](#quantize-a-transformers-model) gives `v_proj` another one than `q_proj` and `k_proj`: put
  it into a stage of its own, or switch the protection off with `lowbit_boundary_protection=0` and
  `lowbit_interior_protection=False`.
- `batches` are keyword arguments of the model, one text each, without padding. For a chat model use
  answers that it wrote itself.
- A block must pass on one tensor, as the blocks of language models do. For any other flow, give
  `HessianCollector` the projections of an unrounded copy as `originals` and call `round_groups`.
- Experts behind a router need `fit=False`: once the projections before it are rounded, the router
  gives an expert other tokens than its original got.
- The model and the hidden states of all batches must fit on the device. For a larger model leave it
  in host memory and pass `device="cuda"`: the GPU then holds one block and one batch at a time
  (Qwen3-4B at 3 bits: at most 3.8 GiB of GPU memory for 7.5 GiB of weights, the same KL
  divergence). Add `run=lambda model, batch: model.model(**batch)` to skip the output layer, which
  would run on the CPU.

[`examples/calibrate_language_model.py`](examples/calibrate_language_model.py) does all steps for a
chat model that fits on one GPU: it collects the model's own answers, calibrates, measures the
divergence on other answers with a 95% interval, and saves the result.

KL divergence from the original model on 64 of its own answers, A8 activations, calibrated on 192
other answers. The size is the same in every column; brackets hold 95% intervals:

| Model | Bits | No calibration | Groups calibrated on the original model | `round_blocks` | To the column before |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 3 | 0.671 | 0.131 | 0.090 | 0.69 [0.67, 0.71] |
| Qwen3-0.6B | 2 | 5.252 | 0.578 | 0.366 | 0.63 [0.61, 0.66] |
| SmolLM2-1.7B-Instruct | 3 | 0.311 | 0.069 | 0.060 | 0.87 [0.82, 0.92] |
| SmolLM2-1.7B-Instruct | 2 | 5.185 | 0.325 | 0.266 | 0.82 [0.79, 0.85] |
| Qwen3-4B | 3 | 0.334 | 0.086 | 0.077 | 0.90 [0.86, 0.95] |
| Qwen3-4B | 2 | 1.505 | 0.398 | 0.359 | 0.90 [0.86, 0.94] |

### Bits under one size limit

Not every projection is worth the same number of bits. `orbitquant.calibration` measures how much a
weight error of each projection changes the output of the model, and spends a fixed size where it
lowers that change the most:

```python
from dataclasses import replace

from orbitquant.calibration import measure_sensitivity, plan_bits

cost = measure_sensitivity(model, names, batches)  # BF16 model, one backward pass per batch
sizes = {name: model.get_submodule(name).weight.numel() for name in names}
config = replace(config, module_bits=plan_bits(cost, sizes, mean_bits=3, groups=groups))
```

- `config.module_bits` holds the width of each listed projection. `round_groups`, `quantize_model`,
  checkpoint conversion and saved artifacts follow it. OrbitQuant 0.23 and older cannot load such an
  artifact.
- `groups` keeps one width for projections that share an input, as GPTQ and the fused runtime need.
- `widths` takes any widths of STQ, for example `(1.5, 1.75, 2, 2.5, 3)`. The default is `(2, 3, 4)`.
- `measure_sensitivity` reads `output.logits` and estimates the KL divergence. For another output,
  pass `score`. Every batch is one random draw: many short texts are better than a few long ones.
- Use text of the kind that the model will see: answers that the model wrote itself for a chat model,
  with all subjects that matter. An expert of a subject that is absent looks unimportant. Judge the
  plan on other texts than it was made from.
- A plan for one kind of text can make another kind worse than equal widths do. Two options limit
  that: `lowest_share=0.25` lets at most a quarter of the weights have the smallest width, and `cost`
  may be a weighted sum of the costs of both kinds, each divided by its own total.

Calibrated rounding comes first; a plan of widths is no substitute for it. Qwen3-0.6B, the answers and
the measure are those of the table above:

| Mean bits | Widths | No calibration | Groups calibrated on the original model | `round_blocks` |
| ---: | --- | ---: | ---: | ---: |
| 3 | equal | 0.671 | 0.131 | 0.090 |
| 3 | planned from 2, 3, 4 | 0.508 | 0.138 | 0.108 |
| 2.5 | planned from 2, 3, 4 | 1.201 | 0.293 | 0.230 |
| 2 | equal | 5.252 | 0.578 | 0.366 |
| 2 | planned from 1.5, 1.75, 2, 2.5, 3 | 3.272 | 0.584 | 0.410 |

Without calibration the plan pays: at 3 bits its divergence is 0.76 times that of equal widths (95%
interval 0.74 to 0.78). After `round_blocks` equal widths are better for this small dense model: the
plan gives 1.20 times their divergence at 3 bits (1.16 to 1.24) and 1.12 times at 2 bits (1.09 to
1.15). `measure_sensitivity` rates a random error, and calibration leaves another one. Judge a plan
against equal widths on your model before you use it.

A plan can pay after calibration where the parts of a model differ more. The experts of Hy4.1-flash,
calibrated and planned from 1.5, 1.75, 2, 2.5 and 3 bits, gave 0.62 times the divergence of equal 2
bits at the same size (0.59 to 0.65, 95 answers of the model). Separate scripts did this: the
library has no adapter for experts yet.

## Quality options

The paper recipe is the baseline. A field defaults to another value only where that value
measured better in quality, speed or memory; every value is stored in the artifact config.
`recipe(name, paper=True)` and `orbitquant.recipes.PAPER_FIELDS` restore the paper fields
(`rotation_rounds=1`, `activation_quantizer="lloyd_max"`, `weight_quantizer="lloyd_max"`,
`output_gain_correction=False`).
Artifacts saved before a default changed load with the value they were quantized with.

| Field | Values | Effect | Runtime cost |
| --- | --- | --- | --- |
| `rotation_rounds` | `"auto"` (default), `1` (paper), `2` | An independent first RPBH round in front of the paper round. The paper block `h` is the largest power of two dividing `d`: `d = 3360` gets `h = 32`, `d = 3840` and `d = 8960` get `h = 256`, so one round spreads an outlier over few coordinates. `"auto"` adds the round where `h < 512`. | One extra RPBH round per activation, shared across the projections of one input. On CUDA the absmax INT8 activation kernel applies it in the same pass for inputs up to 16384 wide: on an RTX 5090 at 4096-9216 tokens the two-round quantizer takes 0.22-0.49 ms at `d = 9536` and 0.05-0.10 ms at `d = 3840`, at most 4% longer than the one-round quantizer of 0.16.0 (0.16.0 ran the round as a separate kernel: 0.57-1.31 ms and 0.12-0.28 ms). At `d = 3360` (`h = 32`) and 9216 tokens it takes 16-19% longer. A norm or modulation prologue keeps its own kernel: with one, the two-round quantizer takes 15-22% longer than the 0.16.0 one-round quantizer at `d = 9536` and `d = 13568`. Lloyd-Max activations get the round from a separate Triton kernel: +0.03-0.06 ms per call at `d = 3840` and +0.07-0.19 ms at `d = 9536` on the same GPU and token counts. MPS runs it as a Metal kernel (+0.06-0.18 ms at 256 tokens, +1.4-1.6 ms at 4096 on an M2 Max). The fused runtime, Krea 2 and the ExecuTorch Vulkan export (blocks up to 1024) support it. |
| `activation_quantizer` | `"auto"` (default), `"lloyd_max"` (paper), `"absmax_int8"` | `"auto"` resolves to `"absmax_int8"` at `activation_bits=8` and to `"lloyd_max"` below. `"absmax_int8"` is per-token absmax INT8 of the rotated input, the numerics of the fused runtime's 8-bit activations; the artifact stores no activation codebook. On Z-Image W4A8 it matched 8-bit Lloyd-Max under the same rotation (LPIPS 0.331 against 0.330, paired difference -0.007 to +0.007). Codebook version 3 builds 8-bit Lloyd-Max tables in about 0.1 s per width, including `d >= 7680`, where version 2 does not converge. | CUDA runs absmax A8 as an INT8 GEMM against the packed W2/W4 weights, the same GEMM class as W4A4. On an RTX 4090 at 4096 tokens an absmax W4A8 projection takes 3.4-6.6x less time than Lloyd-Max A8 (for example 1.01 ms against 6.71 ms with 12288 inputs and 3072 outputs). |
| `weight_quantizer` | `"auto"` (default), `"lloyd_max"` (paper), `"stq"` | `"auto"` resolves to `"stq"` below 8 weight bits and to `"lloyd_max"` at 8. STQ codes 16x16 tiles of the rotated weights as trellis paths. The packed size and the tensor shapes are those of Lloyd-Max codes. The squared error on Gaussian weights is 0.069 / 0.018 / 0.0046 / 0.0003 of the weight energy at 2 / 3 / 4 / 6 bits, against 0.117 / 0.035 / 0.0095 / 0.0007. Projections with a dimension not divisible by 16 keep Lloyd-Max codes. A fused group cannot mix the two formats in weights of one width: quantize such a model with `"lloyd_max"`. OrbitQuant 0.19 and older cannot load STQ artifacts. | Quantization runs a trellis search instead of rounding (see [STQ weights](#stq-weights)). On CUDA an INT8 product reads the tiles directly, and above 768 rows an INT8 GEMM multiplies with tiles decoded for that forward; on MPS and CPU each forward decodes the weight for a dense product, except for up to 8 rows on the CPU (see [Packed Runtime](#packed-runtime)). |
| `adaln_scale` | `"absmax"` (paper implementation), `"mse"` | Per INT4 group, the BF16 scale with the lowest squared error from `absmax x [0.6, 1.15] / {7, 7.5, 8}`. | None: offline only, same packed format. Not recommended: it lowers the weight error but raised the AdaLN output error on 59 of 60 CogVideoX-2B projections (median 10x) and 17 of 32 Z-Image projections. |
| `output_gain_correction` | `False` (default, paper), `True` | Divides the BF16 row norms by `E<u,Q(u)>` of the weight and activation codebooks (`0.9905` per side at 4 bits, `0.8826` at 2). This helps outputs whose weight rows and inputs are aligned and hurts uncorrelated ones. On Z-Image it raised LPIPS against BF16 at W2A4 (+0.016, 95% interval +0.004 to +0.029, worse on 24 of 30 pairs) and did not lower it at W4A4, W4A8 or W3A3, so no setting enables it by default. | None. |
| `outlier_channels` | `{module name: [channels]}` | Input channels kept out of the quantizer and applied as a BF16 side GEMM over their weight columns. `orbitquant.outliers.find_outlier_channels(model, run)` finds channels above `ratio x` the median token RMS from calibration forwards. | A `k`-column BF16 GEMM per projection; not available on the fused block runtime or in checkpoint-streaming conversion. |

`outlier_channels` uses calibration forwards; the other options use no data.

The measurements below predate STQ: their defaults use Lloyd-Max weights.

Measured on Z-Image-Turbo (1024², 10 steps, 10 prompts x 3 seeds, LPIPS against BF16 with the
`dequant_bf16` reference runtime on an RTX 4090, 2026-10-29; intervals are 95% paired
bootstrap):

| Bits | Paper fields | Defaults | Defaults minus paper | Pairs better |
| --- | ---: | ---: | ---: | ---: |
| W4A4 | 0.438 | 0.348 | -0.090 (-0.124 to -0.060) | 27 of 30 |
| W2A4 | 0.643 | 0.632 | -0.011 (-0.029 to +0.012) | 22 of 30 |

W4A8 with the default absmax INT8 activations reaches 0.331, 0.018 below the default W4A4
(-0.032 to -0.004). W3A3 with the defaults reaches 0.505; an earlier 20-pair run measured 0.535
with one round. W2A4 samples are visibly broken with either setting. `adaln_scale="mse"` and
`outlier_channels` changed LPIPS by less than the pair-to-pair spread (95% intervals include
zero). `outlier_channels` cut the geometric-mean output error of the 34 Z-Image FFN `w2`
projections (input peak at a median 35000x the token RMS) by 67%.

FLUX.1-dev keeps one round everywhere (every block is at least 1024), so its default W4A4 is the
paper W4A4. On a GenEval subset (96 prompts, 16 per task, x 2 seeds, 1024², official evaluator,
RTX 6000 Ada, 2026-10-29) it scored 0.641 against 0.615 for BF16 (+0.026, 95% paired interval
-0.020 to +0.074), took 14.1 s per image instead of 21.5 s and peaked at 8.7 GiB instead of
25.1 GiB. A partial W4A8 run (35 images, single- and two-object prompts only) lowered LPIPS
against BF16 by 0.022 relative to W4A4 on the same images (-0.034 to -0.011).

CogVideoX-2B (`d = 1920`, `h = 128`, so `"auto"` adds the round) shows no gain from it at W4A6:
on 12 VBench prompts the default and paper settings differ by less than the pair-to-pair spread
on all eight custom-input dimensions and on frame LPIPS against BF16 (0.339 against 0.326,
-0.022 to +0.052), while the default took 7% longer with 0.16.0 (1656 s against 1547 s) and peaked
1.2 GiB higher. Use `rotation_rounds=1` for such models when speed matters.

## STQ weights

STQ is the weight format of [sushi](https://github.com/beamivalice/sushi), applied here to
RPBH-rotated rows with one BF16 scale per row. New artifacts below 8 bits use it. `weight_bits` and
`module_bits` take every multiple of 1/8 bit from 1 to less than 8 bits:

```python
config = OrbitQuantConfig(weight_bits=2.125)
```

The squared error on Gaussian weights, relative to their energy:

| Bits | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Error | 0.268 | 0.136 | 0.069 | 0.035 | 0.018 | 0.0090 | 0.0046 | 0.0012 | 0.00031 | 0.00008 |

An INT8 product adds about 0.0001 to the error because it rounds the decoded weight to INT8. This
matters from 6 bits on.

`orbitquant.calibration.plan_bits` divides a size limit between the projections (see
[Bits under one size limit](#bits-under-one-size-limit)). OrbitQuant 0.24 and older load STQ
weights only of 1.5, 1.75, 2, 2.5, 3 and 4 bits.

Artifacts without a `weight_quantizer` field contain Lloyd-Max codes, 6-bit weights of an artifact
that OrbitQuant 0.24 or older wrote are always such codes, and both load as before. To write the
old format, set it explicitly:

```python
config = OrbitQuantConfig(weight_bits=4, weight_quantizer="lloyd_max")
```

Set it also where your own code builds the model and then loads the tensors of an older artifact.
The tensors of both formats have the same names and shapes: with the wrong format a safetensors
file loads without an error and the outputs are wrong.

The trellis search dominates quantization time, so `quantization_device="auto"` (the default)
runs it on the GPU of the machine:

| Machine | Device | Time for one billion weights |
| --- | --- | --- |
| NVIDIA GPU, Linux or Windows | `cuda` | 1-2 minutes (RTX 3090 shared with a running model) |
| Apple GPU | `mps` | 8 minutes at 3 and 4 bits, 29 minutes at 2 bits (M2 Max shared with other programs) |
| No supported GPU | `cpu` | 22-30 minutes with the native library (Ryzen 5 5600G), about 50 hours without it (M2 Max) |

With `auto` all NVIDIA GPUs that have 2 GB of memory free work on different layers at the same time;
`CUDA_VISIBLE_DEVICES` or an explicit device such as `cuda:1` limits that. A process of a distributed
launch (`WORLD_SIZE` above 1) uses its own GPU only.

A conversion in `from_pretrained` writes its results to `~/.cache/orbitquant/conversions` every five
minutes and deletes them when the model is loaded. After an interruption the same call continues from
these files. `ORBITQUANT_CONVERSION_DIR` selects another directory.

A progress bar with the remaining time appears after a few seconds, in a log file after 30;
`TQDM_DISABLE=1` hides it. Save the converted model with `save_pretrained()`: loading it needs no search.

The CUDA search needs neither Triton nor nvcc: NVRTC, which PyTorch ships, compiles it at first
use. CI compiles it on Windows, but it has not run on a Windows machine with an NVIDIA GPU. If the
kernels do not compile, Triton takes over, and `auto` without Triton continues on the CPU. Every
device writes the same tiles up to floating-point ties. With `auto` on a Mac the quantized modules
stay on the device of the source model. An explicit `quantization_device` is always used.

The codec is also a C++ library without PyTorch, with CPU and CUDA targets. See its
[README](native-kernels/orbitquant-packed-matmul/orbitquant_stq/README.md).

## Install

```bash
pip install "orbitquant[hf]"
```

PyTorch's Linux wheels supply the matching Triton build used by the CUDA
fallback. Do not install or upgrade Triton independently: doing so can force a
different PyTorch/CUDA stack. Triton compiles a launcher for each kernel with the
C compiler of the host, so install gcc and the Python headers (`gcc` and `python3-dev`
on Debian and Ubuntu). Without them OrbitQuant says so and runs without Triton: some
layers are slower, and fused transformer blocks are not available. The legacy `kernels`
extra remains accepted for command compatibility, so this is also valid:

```bash
pip install "orbitquant[hf,kernels]"
```

The wheels for Linux (x86_64 and ARM64), macOS (Apple silicon) and Windows (x86_64) contain the
native kernels, so nothing is compiled or downloaded later. One wheel serves every PyTorch from
2.10 on, whatever CUDA version it comes with, and every Python from 3.11 on:

| Device | Kernels in the wheel |
| --- | --- |
| CUDA | A library for GPUs from the Volta generation on (compute capability 7.0) |
| Apple GPU | A Metal shader that PyTorch compiles on first use |
| CPU | A library that picks AVX2, AVX-512 or NEON at run time (at most AVX2 on Windows) |

On other platforms, with an older PyTorch or in a repository checkout, OrbitQuant works through
Triton (CUDA) or PyTorch and says so. There you can compile the kernels for your machine with
CMake, a C++17 compiler and, for CUDA, `nvcc` (PyTorch 2.10 or newer is still required):

```bash
orbitquant kernels-install   # compile into ~/.cache/orbitquant/kernels
orbitquant kernels-status    # show which libraries are used
```

See [`docs/kernel-audit.md`](docs/kernel-audit.md) for the full contract.

## Quantize A Transformers Model

Importing `orbitquant` registers the backend with supported Transformers and
Diffusers versions. The default `target_policy="auto"` selects a known
paper policy where applicable and otherwise uses the universal policy.

```python
import orbitquant
from transformers import AutoModel
from orbitquant import OrbitQuantConfig

model_id = "google/vit-base-patch16-224"
model = AutoModel.from_pretrained(
    model_id,
    quantization_config=OrbitQuantConfig(target_policy="auto"),
    low_cpu_mem_usage=True,
)
```

This is checkpoint-level conversion, not post-load module replacement. For each
target weight OrbitQuant reads aligned row tiles from safetensors, closes that
source mapping, and feeds temporary packed files back to the normal
Transformers loader. They need free space for the packed weights in
`~/.cache/orbitquant/conversions`, which is checked first; `ORBITQUANT_CONVERSION_DIR` selects
another disk.
Peak model-side memory is bounded by packed resident state, one source row
tile, quantization workspace, intentionally skipped state, and runtime
overhead. The full source transformer is never resident at once.

Save an offline packed artifact without loading the source model again:

```python
model.save_pretrained("./model-orbitquant-w4a4", max_shard_size="2GB")
```

Load the packed artifact after importing the backend:

```python
import orbitquant
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "./model-orbitquant-w4a4",
    device_map="auto",
)
```

Pre-quantized Diffusers artifacts default their remaining compute modules to
BF16 when no dtype is supplied. This keeps activations on the packed W4A4 CUDA
path instead of the much slower FP32 compatibility path. An explicit dtype is
always honored, and on-the-fly source conversion keeps the source dtype.

Named recipes are `w4a4`, `w3a3`, `w2a4`, `w2a3`, `w4a6`, and `w4a8` (absmax INT8
activations). They create a normal `OrbitQuantConfig` with `target_policy="universal"` and
the library defaults otherwise, so every field can be overridden; the known models need
`target_policy="auto"` for their own policy. `recipe(name, paper=True)` pins the paper fields
listed under [Quality options](#quality-options).

For an unknown architecture resolved to `target_policy="universal"`, W2 uses
mixed-bit protection by default: out-of-block and the first/last four indexed
blocks use W4, separate interior Q/K projections remain W2, and the other
interior projections use W3. `inspect_linear_module_policy()` reports the
effective `weight_bits` for every module. Widths below 2 bits are protected in the same way. Set
`lowbit_interior_protection=False` to retain the legacy uniform-W2 interior. Widths above 2 bits have
no protection, so a model at 2.5 bits can be less accurate than the protected one at 2 bits.
The policies of the paper models keep a W2 interior unless
`lowbit_interior_protection=True`; their boundary blocks use W4 as well. The
uniform W2 of the paper is `recipe("w2a4", paper=True, target_policy="auto",
lowbit_boundary_protection=0)`.

Bounded on-the-fly conversion requires safetensors and the Transformers 5
weight-conversion APIs. Local paths and Hub model IDs use the normal
`revision`, `variant`, token/auth, `device_map`, `max_memory`, CPU, and disk
offload arguments. Pickle/`.bin` checkpoints fail with an actionable error;
use the explicit post-load helper only when accepting that it has no
checkpoint-level memory guarantee.

## Inspect Coverage

Inspect a model before replacing modules:

```python
from orbitquant import inspect_linear_module_policy, recipe
from transformers import AutoModel

model = AutoModel.from_pretrained("your-org/your-transformer")
report = inspect_linear_module_policy(model, recipe("w4a4"))

print(report["action_counts"])
print(report["quantized_modules"])
print(report["skipped_modules"])
print(report["unsupported_linear_modules"])
```

The universal policy quantizes every registered linear-compatible module except
known embeddings, timestep modules, task/output heads, and explicit skips. It
does not depend on names such as `layers`, `blocks`, or a particular model
class. A linear inside an AdaLN norm (`AdaLayerNorm*`, `*NormZero*`,
`*AdaNorm`) uses the INT4 RTN AdaLN path, and a linear inside a timestep, text
or patch embedder stays BF16, whatever the attribute is called. Configs saved
before this rule carry no `target_policy_version` and load as version 1, the
name-token classification they were quantized with.

On the published transformer configs (built on the meta device, 2026-10-29) version 2
classifies:

| Model | Linears | OrbitQuant | AdaLN INT4 | BF16 | AdaLN INT4 under version 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLUX.1-dev | 504 | 418 | 76 | 10 | 76 |
| FLUX.1-schnell | 502 | 418 | 76 | 8 | 76 |
| FLUX.2-dev | 203 | 192 | 3 | 8 | 3 |
| Z-Image-Turbo | 276 | 238 | 32 | 6 | 32 |
| Wan 2.1 T2V 1.3B | 306 | 300 | 0 | 6 | 0 |
| CogVideoX-2B | 245 | 180 | 60 | 5 | 0 |
| CogVideoX-5B | 341 | 252 | 84 | 5 | 0 |
| HunyuanVideo | 547 | 440 | 80 | 27 | 0 |
| SD3.5 Medium | 392 | 337 | 48 | 7 | 0 |
| SD3.5 Large | 536 | 453 | 76 | 7 | 0 |
| PixArt-Sigma XL | 286 | 280 | 1 | 5 | 0 |

The modulation linears outside AdaLN INT4 are the final `norm_out.linear`
(`AdaLayerNormContinuous`) and the two HunyuanVideo token-refiner `norm_out.linear`; they stay
BF16. Wan 2.1 modulates through parameter tables and a shared time projection, so it has no
per-block AdaLN linear.

Qwen2.5-VL is supported by the universal policy, including W4A6 text and vision
attention/FFN projections. Token embeddings, the language output head and the
vision patch embedding remain unquantized. Packed loading is tested with both
text-only and image-token forwards.

Use `modules_to_convert` as an allowlist and define AdaLN/skips with exact names,
substrings, or glob patterns:

```python
from orbitquant import OrbitQuantConfig

config = OrbitQuantConfig(
    modules_to_convert=["backbone.*.projection"],
    modules_to_use_adaln=["backbone.*.modulation"],
    modules_to_not_convert=["*.sensitive_output"],
)
```

Explicit dtype overrides remain available through `modules_dtype_dict`.

## Quantize An Instantiated Module

For ordinary PyTorch models or frameworks that do not use Hugging Face loading
hooks, or as an explicit compatibility fallback:

```python
from orbitquant import quantize_model, recipe

summary = quantize_model(
    model,
    recipe("w4a4"),
    quantization_device="cuda",
)
print(summary.quantized_modules)
```

Here `staging_mode="streaming"` limits device staging per module only. The
source model is already loaded, so this helper does not make a bounded host-RAM
claim.

The replacement supports arbitrary leading dimensions and treats the final
dimension as `in_features`, including sequence, image-token, and video-token
layouts.

## Custom Linear Modules

Register a module whose forward operation is equivalent to `F.linear`. The
adapter describes only its source weight layout and feature attributes:

```python
from orbitquant import register_linear_adapter

register_linear_adapter(
    MyLinear,
    weight_layout="in_out",
    in_features_attr="input_size",
    out_features_attr="output_size",
)
```

OrbitQuant stores every replacement in canonical `[out_features, in_features]`
layout. Modules with additional routing, tensor-parallel communication, sparse
expert selection, or non-linear forward semantics need an architecture-aware
adapter; the inspection report lists unregistered linear candidates instead of
silently replacing them.

## Diffusers

Quantize the denoiser while loading an arbitrary compatible pipeline:

```python
import torch
import orbitquant
from diffusers import DiffusionPipeline
from orbitquant import (
    OrbitQuantConfig,
    build_diffusers_pipeline_quantization_config,
)

model_id = "black-forest-labs/FLUX.1-schnell"
qconfig = build_diffusers_pipeline_quantization_config(
    OrbitQuantConfig(target_policy="auto"),
    components="transformer",
)
pipe = DiffusionPipeline.from_pretrained(
    model_id,
    quantization_config=qconfig,
    torch_dtype=torch.bfloat16,
)
pipe.enable_model_cpu_offload()
```

Use sequential offload without an OrbitQuant-specific hook or preparation step:

```python
pipe = DiffusionPipeline.from_pretrained(
    model_id,
    quantization_config=qconfig,
    torch_dtype=torch.bfloat16,
)
pipe.enable_sequential_cpu_offload()
```

Save the packed pipeline for later prequantized loading:

```python
pipe.save_pretrained("./pipeline-orbitquant", safe_serialization=True)
```

The default component is only `transformer`; text encoders require an explicit
component opt-in. Diffusers uses the same safetensors row-sliced conversion and
normal `PipelineQuantizationConfig` loading path. Unknown architectures receive
structural `target_policy="auto"` coverage, not a quality guarantee; inspect the
policy and validate output quality before publishing an artifact.

`Kandinsky6Transformer3DModel` resolves to `target_policy="kandinsky6"`.
It quantizes attention and feed-forward projections in both text branches and
the joint video/audio blocks, including cross-modal attention. Timestep and
AdaLN modulation projections stay FP32, matching Diffusers' precision policy;
input embeddings and final video/audio projections retain their source precision.
This requires a Diffusers version that provides the Kandinsky 6 classes.
See [Kandinsky 6 inference](docs/kandinsky6-runtime.md) for opt-in attention,
pointwise, projection reuse and normalization optimizations.

Published FLUX, Z-Image, and Wan repositories are compact Diffusers component
artifacts. Their model cards contain the matching pipeline code and validation
evidence.

Load a published component artifact together with its recorded source pipeline:

```python
import torch
from huggingface_hub import snapshot_download
from orbitquant import load_quantized_pipeline_from_artifact

artifact_dir = snapshot_download(
    "WaveCut/FLUX.1-schnell-OrbitQuant-W4A4",
    repo_type="model",
)
pipe = load_quantized_pipeline_from_artifact(
    artifact_dir,
    torch_dtype=torch.bfloat16,
    runtime_mode="auto_fused",
)
```

## Reproduce Load Memory

The memory harness runs ordinary, on-the-fly, and prequantized loads in separate
processes and reports RSS separately from mmap virtual size:

```bash
python scripts/measure_streaming_load_memory.py \
  --framework transformers \
  --model-id google/vit-base-patch16-224 \
  --prequantized-model-id ./vit-base-orbitquant \
  --torch-dtype bfloat16 \
  --output ./memory-results.json
```

One CPU/MPS host run with Torch 2.12.1 measured:

| Load | Peak RSS | Virtual/mmap peak | Resident state | Disk artifact | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 source | 705.7 MiB | 416.3 GiB | 164.8 MiB | 330.3 MiB | 1.57 s |
| On-the-fly OrbitQuant | 436.6 MiB | 416.4 GiB | 43.4 MiB | 330.3 MiB source | 3.01 s |
| Prequantized | 331.3 MiB | 415.9 GiB | 43.4 MiB | 43.5 MiB | 0.14 s |

The streaming run processed 324.0 MiB of selected source tensors with a 9.0
MiB largest source tensor, retained no full dequantized cache, and reported no
source-release failure. CUDA allocated/reserved and NVML fields are emitted
when CUDA and NVML are available; they were unavailable for this Mac run.

## Packed Runtime

`runtime_mode="auto_fused"` is the default. A layer keeps its weight packed and
computes each forward like this:

| Device | STQ weights | Lloyd-Max weights |
| --- | --- | --- |
| CUDA | An INT8 product that decodes the tiles in registers. More than 768 rows: tiles to INT8 with a Triton kernel, then an INT8 GEMM | W4A4: a fused INT8 GEMM on the packed codes, from 2048 rows on a decode to INT8 in bounded chunks and `torch._int_mm`. Up to 8 rows multiply with the packed codes directly |
| Apple GPU | Tiles to a dense weight on the GPU, then a dense product | A Metal shader that multiplies with the packed codes |
| CPU | A few hundred outputs at a time: tiles to dense weights, then a dense product. Up to 8 rows multiply with the tiles directly | A product with the packed codes |

Where a decoded weight appears, it exists for one forward and one layer.
Exceptions:

- Without Triton, as on Windows, the product with the tiles also takes more than 768
  rows, and INT4 AdaLN layers keep a dense BF16 weight.
- Triton does not compile the INT8 GEMM for NVIDIA GPUs before Ampere. There STQ layers
  take the product with the tiles for every number of rows. On Volta (V100) more than
  256 rows of FP16 inputs (128 at other widths than 2, 3 and 4 bits) still use a dense weight, decoded for each forward, unless the
  activations are absmax INT8. GPUs before Volta use it for more than 8 rows.
- Lloyd-Max layers on GPUs before Ampere also use such a dense weight for more than 8
  rows. Without Triton or above the limit below they use packed kernels that need no
  tensor cores.
- Without the native CPU library, CPU layers keep a dense copy of their weight.
- Without the native CUDA library, Lloyd-Max layers decode a dense weight for each
  forward up to `ORBITQUANT_TRANSIENT_DEQUANT_MAX_MB` (512) of BF16 weight, and larger
  ones use a slower Triton kernel. `ORBITQUANT_STRICT_PACKED=1` allows only the
  Triton kernel.

Each of these cases writes one warning with the reason, except where the platform
offers nothing better. `orbitquant kernels-status` prints the libraries in use, and
`layer.last_effective_runtime_mode` the path a layer took.

End-to-end FLUX.2 Klein 9B numbers for the released package are recorded in
[docs/flux2-klein-9b-sdnq-vs-orbitquant.md](docs/flux2-klein-9b-sdnq-vs-orbitquant.md):
on a single RTX PRO 6000, OrbitQuant 0.5.0's hot median (1.164 s at
1024x1024/4 steps) is 3.2% faster than unquantized BF16 and 8.6% faster than
SDNQ UINT4, with 12.51 GB peak CUDA allocated memory versus BF16's 34.72 GB.

Use the explicit reference path for compatibility or numerical debugging:

```python
config = orbitquant.recipe("w4a4", runtime_mode="dequant_bf16")
```

The CUDA paths replace the codebook values with INT8 values and one scale per
codebook: the Lloyd-Max centroids of weights and activations, and the STQ values.
Packed weights and artifact size do not change. Use `dequant_bf16` when the exact
codebook values are required.

PyTorch 2.9 CUDA users can reduce allocator reservation during native diffusion
inference by setting the allocator before Python starts:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python generate.py
```

See [`docs/kernel-audit.md`](docs/kernel-audit.md) for tested shapes, benchmark methodology, and
the build of the native libraries.

## Fused Transformers

The transformer blocks of supported diffusion models can run fused:
the projections that read one input (attention Q|K|V, SwiGLU gate|up, the two
streams of a joint attention) form one weight matrix and one INT8-surrogate
GEMM, the RMSNorm/LayerNorm and AdaLN modulation in front of them run in the
activation-quantization prologue, and SwiGLU, sigmoid gates and gated residual
updates run in the GEMM epilogue. Q/K normalization and RoPE are one kernel,
and attention uses an INT8 Q.K^T / FP16-accumulated P.V kernel (the
SageAttention v1 scheme); blocks whose Q/K RMSNorm scales one channel far above
the rest keep BF16 attention.

A fused checkpoint stores only the fused groups and records the layout in its
`quantization_config`, so the usual loader returns the fused transformer:

```python
import torch
import orbitquant  # registers the loader
from diffusers import Krea2Pipeline

pipe = Krea2Pipeline.from_pretrained(
    "WaveCut/Krea-2-Turbo-OrbitQuant-W4A4", torch_dtype=torch.bfloat16
).to("cuda")
```

Fuse a per-projection checkpoint on the host and save it:

```python
import torch
from diffusers import Flux2Transformer2DModel
from orbitquant import fused

transformer = Flux2Transformer2DModel.from_pretrained(
    model_dir, subfolder="transformer", torch_dtype=torch.bfloat16
)
fused.fuse(transformer)  # attention="flash" keeps BF16 attention everywhere
fused.save_pretrained(transformer, "fused/transformer")
```

`orbitquant.fused.fuse_component_artifact(model, source_dir, output_dir)` does
the same for an `orbitquant-v1` component artifact, and
`load_orbitquant_artifact` loads the result fused.

| Family | Transformer class | Fused blocks |
| --- | --- | --- |
| Krea 2 | `Krea2Transformer2DModel` | Q\|K\|V\|gate, gated output, SwiGLU; W8A8 down projections; the text fusion runs once per prompt and batch-1 forwards skip the padded prompt rows |
| FLUX.2 | `Flux2Transformer2DModel` | double-stream (per-stream Q\|K\|V, gated residuals) and single-stream blocks; reference-image KV cache |
| Ideogram 4 | `Ideogram4Transformer2DModel` | sandwich-norm blocks with row-indexed modulation |
| Qwen-Image 2.1 | `QwenImage21Transformer2DModel` | block-causal prefill and KV-cached decode |
| MiniMax-H3 | `MiniMaxH3Transformer3DModel` | per-row (timestep, modality) AdaLN tables, partial rotate-half RoPE |
| MiniMax-H3-Image | `MiniMaxH3ImageTransformer2DModel` | the MiniMax-H3 blocks; `minimax_h3.tabulate_modulation(model, timesteps)` replaces the per-block AdaLN projections and the timestep MLP with tables for a fixed timestep set (the six-step schedule drops 13.0B of the 33.1B parameters); a timestep outside the set raises `ValueError` |
| Boogu-Image | `BooguImageTransformer2DModel` | refiner, single- and double-stream blocks; 8-bit activations |
| FLUX.3 Klein | `flux3.dit.DiT` (Black Forest Labs' `flux3` package) | per-mode and single-stream blocks: Q\|K\|V, SwiGLU, gated residuals; one sample at a time |
| MOSS-Image | `MOSSImageTransformer` (the model's `pipeline_moss_image.py`) | joint image/text blocks: RMSNorm and shared AdaLN prologues, Q\|K\|V, SiTU gate\|up, gated residuals; one sample at a time |
| Fibo 2.0 | `BriaFibo2Transformer2DModel` | Z-Image blocks with per-token (noisy/clean) modulation tables, sandwich post-norms and tanh gates as row kernels; gated cross-attention of the five injection blocks; Perceiver layers; SwiGLU halves padded to whole interleave chunks; 8-bit activations; one sample at a time |
| Vimoo 1.0 / 1.0-Lite | `VimooTransformer3DModel` (the Vimoo-AI Diffusers fork) | dual-stream video/text blocks: LayerNorm and shift-scale prologues (two-row tables for the observed first frame of Lite image-to-video), Q\|K\|V with QK RMSNorm and interleaved RoPE, gated residuals, GELU (exact for Lite) MLPs in row chunks; Lite's separately stored output biases; padded text rows skipped; 8-bit activations; one sample at a time |
| Kandinsky ImageSR 2.0 / 6.0 VSR 2.0 | `KandinskyImageSRBakedTransformer3DModel` (the `kandinsky_image_sr` package), `Kandinsky6SRTransformer3DModel` | LayerNorm and shift-scale prologues, Q\|K\|V with Q/K RMSNorm and interleaved 3D RoPE, gated residuals, erf-GELU feed-forward; ImageSR reads its baked modulation and zero-text cross-attention tables; VSR runs NABLA block-sparse attention as INT8 Q.K^T / FP16 P.V over the selected 64-token blocks (`attention="int8"`, otherwise BF16 flex attention); one sample at a time |

Groups take the activation width of their projections unless the layout
overrides it: `fuse(..., activation_bits={"qkv": 8})` gives a group 8-bit
activations (per-token absmax INT8 of the rotated input). Boogu-Image runs all
its groups this way because its 3360 channels only allow a 32-wide rotation
block; the GEMMs stay INT8, so the wider codes cost almost no speed. Low-bit
artifacts with mixed weight widths (boundary and interior protection) fuse into
row segments of one GEMM.

Components without a block family can still run their OrbitQuant projections
on the fused runtime: `fused.fuse_linears(model)` replaces every loaded
`OrbitQuantLinear` with a `FusedLinear` (one INT8 GEMM over the projection's
packed rows) and quantizes its input per token, by default with 8-bit absmax
activations. Text encoders that run once per prompt use it:

```python
import orbitquant
from orbitquant import fused
from transformers import AutoModel

encoder = AutoModel.from_pretrained(text_encoder_dir, device_map={"": "cuda"})
fused.fuse_linears(encoder)  # activation_bits=4 keeps the Lloyd-Max codes
```

The fused runtime needs CUDA and Triton. Run inference under `torch.no_grad()`
or `torch.inference_mode()`. Fused weights are frozen parameters, so model CPU
offload and Diffusers block-level group offloading (including streamed
`use_stream=True` prefetching) move them with their blocks; leaf-level group
offloading does not, because a fused block reads its groups directly instead of
calling them. Stream without `record_stream`: recorded streams keep every
streamed block reserved until the compute stream has used it, which grew
MiniMax-H3's GPU memory to its 12 GiB cap (5.1 GiB without).
`orbitquant.runtime.krea2` from 0.10 remains for existing deployments.

### VAE runtime

Two helpers move the VAE convolutions of the Kandinsky super-resolution models to W8A8
implicit-GEMM kernels (INT8 activations with one absmax scale per pixel, INT8 weights per output
channel). Nearest-2x upsampling followed by a 3x3 convolution runs as four 2x2 phase
convolutions at low resolution, so the upsampled map is never stored. Both need CUDA, Triton
and BF16 inference without gradients, change decoded pixels slightly, and return an
installation with `restore()`:

```python
import torch
from orbitquant.runtime.autoencoder_kl import install_autoencoder_kl_int8
from orbitquant.runtime.kandinsky6_sr import (
    install_kandinsky6_sr_upscaler,
    install_kandinsky6_sr_vae,
)

flux_vae.to(memory_format=torch.channels_last)
install_autoencoder_kl_int8(flux_vae)  # Diffusers AutoencoderKL: ResnetBlock2D, Upsample2D,
                                       # output GroupNorm+SiLU, one-head mid-block attention
install_kandinsky6_sr_vae(pipe.vae)    # K-VAE: fused channel RMSNorm/FiLM/SiLU everywhere,
                                       # INT8 resnet convolutions and upsampling in the decoder
install_kandinsky6_sr_upscaler(pipe.latent_upscaler)  # fused modulated norms
```

On an RTX 5090, the 25 VAE tiles of a 4x ImageSR upscale to 4096x4096 decode in 0.98 s
(2.04 s with the `torch.compile`d BF16 decoder). The model cards of
`WaveCut/Kandinsky-ImageSR-2.0-OrbitQuant-W4A8` and
`WaveCut/Kandinsky-6.0-VSR-2.0-distilled2steps-OrbitQuant-W4A8` give the end-to-end setup,
quality and memory.

## Validated Architecture Coverage

The integration suite instantiates and inventories encoder-only, decoder-only,
encoder-decoder, causal LM, and vision transformer families:

| Family | Projection type |
| --- | --- |
| BERT | `torch.nn.Linear` |
| GPT-2 | Hugging Face `Conv1D` with transposed source weights |
| GPTBigCode | `torch.nn.Linear`, including multi-query attention |
| Llama | `torch.nn.Linear`, including GQA projections |
| T5 | encoder and decoder `torch.nn.Linear` projections |
| ViT | vision transformer `torch.nn.Linear` projections |

The paper-aligned release artifacts remain FLUX.1-schnell, Z-Image-Turbo, and
Wan 2.1 T2V. FLUX.2 Klein is an additional validated diffusion target.

Architecture coverage means the model can be discovered, quantized, executed,
saved, and restored through the same public quantization API. It does not guarantee a
quality-preserving bit setting. OrbitQuant was evaluated in the paper on image
and video diffusion transformers; language and classification models can be
more sensitive, and their quality must be measured before publishing a
checkpoint. The library exposes module overrides for such recipes but does not
silently substitute a different quantization algorithm.

## Method Conformance

The implementation follows the paper's shared data-agnostic basis:

- RPBH permutation, Rademacher signs, block FWHT, and orthonormal scaling.
- Offline folded weight rotation with BF16 row norms and quantized unit
  directions.
- Online per-token norm, normalized activation rotation, nearest-centroid
  quantization, and rescaling.
- One fixed codebook per `(input dimension, bit width, algorithm version)` and
  no prompt, timestep, or calibration statistics.
- INT4 group-64 RTN for model policies that identify dynamic AdaLN projections.

GPTQ rounding (`orbitquant.gptq`) is not part of the paper's method: it uses calibration data
to choose codes within the same codebook and format. The default quantizer never calls it.
The [quality options](#quality-options) are outside the paper recipe;
`recipe(name, paper=True)` keeps it.

The detailed requirement matrix is in
[`docs/paper-methodology-audit.md`](docs/paper-methodology-audit.md).

## Citation

If you use OrbitQuant in research, cite the original paper describing the
method:

> Donghyun Lee, Jitesh Chavan, Duy Nguyen, Sam Huang, Liming Jiang,
> Priyadarshini Panda, Timo Mertens, and Saurabh Shukla. "OrbitQuant:
> Data-Agnostic Quantization for Image and Video Diffusion Transformers."
> arXiv:2607.02461, 2026. https://doi.org/10.48550/arXiv.2607.02461

```bibtex
@misc{lee2026orbitquant,
  title         = {OrbitQuant: Data-Agnostic Quantization for Image and Video Diffusion Transformers},
  author        = {Lee, Donghyun and Chavan, Jitesh and Nguyen, Duy and Huang, Sam and Jiang, Liming and Panda, Priyadarshini and Mertens, Timo and Shukla, Saurabh},
  year          = {2026},
  eprint        = {2607.02461},
  archiveprefix = {arXiv},
  primaryclass  = {cs.CV},
  doi           = {10.48550/arXiv.2607.02461},
  url           = {https://arxiv.org/abs/2607.02461},
}
```

## Development

```bash
uv sync --extra hf --extra dev
uv run pytest -q
uv run ruff check .
```

## License

OrbitQuant is licensed under Apache-2.0. Model artifacts retain the license and
provenance of their source checkpoints.
