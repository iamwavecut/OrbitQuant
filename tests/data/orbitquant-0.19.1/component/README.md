---
base_model: orbitquant/tiny
license: mit
tags:
- orbitquant
- quantized
- diffusers
- diffusion-transformer
---

# orbitquant/tiny OrbitQuant W4A4

This repository contains a compact OrbitQuant transformer-component artifact for the source Diffusers model listed above. It is intended to be loaded into the original pipeline, not used as a standalone Diffusers pipeline repository.

OrbitQuant is a calibration-free post-training quantization method for image and video diffusion transformers. This artifact keeps the text encoders, VAE, embeddings, timestep MLP, and final heads in the source precision by default and replaces the transformer linear projections with OrbitQuant modules.

## Usage

Install OrbitQuant and the Hugging Face runtime dependencies:

```bash
pip install "orbitquant[hf,kernels]>=0.9.1"
```

Download this model repository as an OrbitQuant artifact, then load the source Diffusers pipeline with the quantized component patched in:

```python
import torch
from huggingface_hub import snapshot_download
from orbitquant import load_quantized_pipeline_from_artifact

artifact_id = "WaveCut/tiny-OrbitQuant-W4A4"

artifact_dir = snapshot_download(artifact_id, repo_type="model")
pipe = load_quantized_pipeline_from_artifact(
    artifact_dir,
    torch_dtype=torch.bfloat16,
    runtime_mode="auto_fused",
)
pipe.enable_model_cpu_offload(device="cuda")

result = pipe(
    prompt="A precise product photo of a red ceramic mug on a wooden desk",
)
```

### Convert the source checkpoint on load

For a safetensors source checkpoint, OrbitQuant can row-stream the denoiser into packed weights through the normal Diffusers loader. Use sequential offload by replacing the final call with `pipe.enable_sequential_cpu_offload()`.

```python
import torch
import orbitquant
from diffusers import DiffusionPipeline
from orbitquant import (
    OrbitQuantConfig,
    build_diffusers_pipeline_quantization_config,
)

qconfig = build_diffusers_pipeline_quantization_config(
    OrbitQuantConfig(target_policy="auto"),
    components="transformer",
)
pipe = DiffusionPipeline.from_pretrained(
    "orbitquant/tiny",
    quantization_config=qconfig,
    torch_dtype=torch.bfloat16,
)
pipe.enable_model_cpu_offload()
```

`runtime_mode="auto_fused"` is the default optimized runtime. On CUDA, the `kernels` extra provides the Triton packed fallback; a locally built native CUDA package is preferred automatically when installed. On MPS, build and install the native Metal package from the OrbitQuant source tree. See the [OrbitQuant runtime instructions](https://github.com/iamwavecut/OrbitQuant/blob/main/docs/kernel-audit.md#local-native-package). Use `runtime_mode="dequant_bf16"` only as an explicit compatibility/debug reference path.

## Validation Status

- Native BF16-vs-OrbitQuant comparison: included when the visual matrix below is present.
- Release-grade paper metrics: not applicable to this extra target.
- The model card reports artifact-level validation status only.

## Quantization

- Method: `orbitquant`
- Bits: `W4A4`
- Runtime mode: `dequant_bf16`
- Activation kernel backend: `cpu`
- Activation normalization epsilon: `1e-10`
- Quantization device: `cpu`
- Weight quantization backend: `torch_reference`
- Target policy: `generic_dit`
- AdaLN policy: `int4_rtn_group64_bf16_activation`
- AdaLN group size: `64`
- AdaLN group-size note: paper default.
- Rotation: `rpbh`
- Rotation seed: `0`
- Block size: `paper`
- Block size policy: `largest_power_of_two_dividing_dim`
- Codebook: `lloyd_max`
- Codebook version: `3`
- Quantized transformer modules: `1`
- AdaLN INT4 modules: `1`
- Skipped modules: `1`
- Calibration data: none
- Text encoders and VAE: left in source precision by default

## Visual Comparison

Validation status: comparison asset missing. This artifact does not include a generation comparison matrix.

## Source

- Model: `orbitquant/tiny`
- Revision: `main`
- Source license: `mit`
- OrbitQuant paper: https://arxiv.org/abs/2607.02461

## Artifact Files

- `model.safetensors`: packed OrbitQuant/INT4 module tensors.
- `quantization_config.json`: serialized OrbitQuant runtime settings.
- `orbitquant_manifest.json`: source provenance, policies, module lists, and checksums.
- `orbitquant_codebooks.safetensors`: Lloyd-Max codebooks.
- `orbitquant_rotations.safetensors`: deterministic RPBH rotation metadata.

## Limitations

- This is a transformer-component artifact; load it into the source pipeline as shown above.
- Guaranteed on-the-fly bounded-memory conversion requires a safetensors source checkpoint. Unknown architectures have structural coverage only and require policy inspection plus quality validation.
- CUDA and MPS `auto_fused` inference requires a packed matmul kernel and fails loudly when the required kernel is unavailable. The explicit `dequant_bf16` reference mode materializes dequantized weights before BF16 matmul.
- Quality depends on the source model and bit setting. Very low-bit settings can degrade prompt following or visual detail.
