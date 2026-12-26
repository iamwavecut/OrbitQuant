import re
from dataclasses import replace
from pathlib import Path

import pytest

import orbitquant
from orbitquant.artifacts import OrbitQuantManifest, render_model_card
from orbitquant.config import OrbitQuantConfig


def _manifest_for_model(
    model_id: str,
    bits: tuple[int, int] = (4, 4),
    *,
    checksums: dict[str, str] | None = None,
    quantization_staging_mode: str = "unknown",
) -> OrbitQuantManifest:
    config = OrbitQuantConfig(
        weight_bits=bits[0],
        activation_bits=bits[1],
        target_policy="auto",
    )
    return OrbitQuantManifest.from_config(
        config,
        source_model_id=model_id,
        source_revision="abc123",
        source_license="unknown",
        quantized_modules=["transformer_blocks.0.attn.to_q"],
        skipped_modules=["text_encoder"],
        checksums=checksums
        or {
            "assets/image_generation_comparison_matrix.webp": "2" * 64,
            "assets/original_vs_orbitquant_seed0.webp": "0" * 64,
            (
                "reports/native/sample-report/assets/"
                "image_generation_comparison_matrix.webp"
            ): "1" * 64,
        },
        quantization_staging_mode=quantization_staging_mode,
    )


def test_model_card_renders_rotation_and_codebook_metadata():
    config = OrbitQuantConfig(
        weight_bits=3,
        activation_bits=3,
        target_policy="z_image",
        rotation_seed=9,
        block_size="paper",
    )
    manifest = OrbitQuantManifest.from_config(
        config,
        source_model_id="Tongyi-MAI/Z-Image-Turbo",
        source_revision="abc123",
        source_license="unknown",
        quantized_modules=["transformer_blocks.0.attn.to_q"],
        skipped_modules=["text_encoder"],
        checksums={
            "assets/image_generation_comparison_matrix.webp": "0" * 64,
        },
    )

    card = render_model_card(manifest)

    assert "snapshot_download" in card
    assert "load_quantized_pipeline_from_artifact" in card
    assert "pipe.enable_model_cpu_offload(device=\"cuda\")" in card
    assert "### Convert the source checkpoint on load" in card
    assert "build_diffusers_pipeline_quantization_config" in card
    assert "pipe.enable_sequential_cpu_offload()" in card
    assert "requires a safetensors source checkpoint" in card
    assert "    device=\"cuda\"," not in card
    assert "load_quantized_pipeline_component" not in card
    assert "component=\"transformer\"" not in card
    assert "with the quantized component patched in" in card
    assert "not used as a standalone Diffusers pipeline repository" in card
    assert "- Rotation seed: `9`" in card
    assert "- Block size: `paper`" in card
    assert "- Block size policy: `largest_power_of_two_dividing_dim`" in card
    assert "- Codebook version: `3`" in card
    assert "- Target policy: `z_image`" in card
    assert "- Quantized transformer modules: `1`" in card
    assert "## Native Settings" in card
    assert "## Validation Status" in card
    assert "Release-grade GenEval metrics: not included in this artifact." in card
    assert "## Visual Comparison" in card
    assert (
        "![assets/image_generation_comparison_matrix.webp]"
        "(assets/image_generation_comparison_matrix.webp)"
    ) in card


@pytest.mark.parametrize(
    ("options", "arguments"),
    [
        ({"weight_bits": 3, "activation_bits": 3}, "weight_bits=3, activation_bits=3"),
        (
            {"weight_bits": 4, "activation_bits": 8, "weight_quantizer": "lloyd_max"},
            'weight_bits=4, activation_bits=8, weight_quantizer="lloyd_max"',
        ),
    ],
)
def test_model_card_converts_the_source_to_the_formats_of_the_artifact(options, arguments):
    manifest = OrbitQuantManifest.from_config(
        OrbitQuantConfig(target_policy="auto", **options),
        source_model_id="example/model",
        source_revision="abc123",
        source_license="unknown",
        quantized_modules=["transformer_blocks.0.attn.to_q"],
        skipped_modules=[],
    )
    call = f"    OrbitQuantConfig({arguments}),\n"
    assert call in render_model_card(manifest)
    config = eval(call.strip().rstrip(","), {"OrbitQuantConfig": OrbitQuantConfig})
    assert config == OrbitQuantConfig(**options)


@pytest.mark.parametrize(
    ("options", "snippet"), [({"weight_bits": 1.5}, True), ({"module_bits": {"a": 3}}, False)]
)
def test_model_card_of_new_widths_needs_the_release_that_wrote_it(options, snippet):
    manifest = OrbitQuantManifest.from_config(
        OrbitQuantConfig(activation_bits=8, **options),
        source_model_id="example/model",
        source_revision="abc123",
        source_license="unknown",
        quantized_modules=["a", "b"],
        skipped_modules=[],
        module_bits=options.get("module_bits"),
    )
    assert OrbitQuantManifest.from_dict(manifest.to_dict()) == manifest
    card = render_model_card(manifest)
    assert f'pip install "orbitquant[hf]>={orbitquant.__version__}"' in card
    assert ("OrbitQuantConfig(weight_bits=1.5, activation_bits=8)" in card) == snippet
    assert ("### Convert the source checkpoint on load" in card) == snippet


def test_model_card_reports_mixed_module_weight_widths():
    config = OrbitQuantConfig(
        weight_bits=2,
        activation_bits=4,
        target_policy="universal",
    )
    quantized_modules = [
        "layers.1.attention.to_q",
        "layers.1.attention.to_v",
        "layers.1.feed_forward.w1",
        "layers.5.attention.to_q",
    ]
    manifest = OrbitQuantManifest.from_config(
        config,
        source_model_id="example/model",
        source_revision="abc123",
        source_license="unknown",
        quantized_modules=quantized_modules,
        skipped_modules=[],
        module_bits={
            "layers.1.attention.to_v": 3,
            "layers.1.feed_forward.w1": 3,
            "layers.5.attention.to_q": 4,
        },
    )

    card = render_model_card(manifest)

    assert "- Module weight-width counts: `W2: 1, W3: 2, W4: 1`" in card


def test_model_card_renders_native_validation_evidence_without_raw_records():
    manifest = _manifest_for_model("black-forest-labs/FLUX.1-schnell")
    benchmark_summary = {
        "published_summary": "compact",
        "raw_generation_records": "local-only",
        "native_smoke": {
            "proof_format": "orbitquant-native-smoke-v1",
            "comparison_asset_path": "assets/image_generation_comparison_matrix.webp",
            "paired_prompt_seed_count": 2,
            "paired_prompt_seed_keys": [
                ["flux1-schnell-native", "0", "simple-object"],
                ["flux1-schnell-native", "1", "counting"],
            ],
            "splits": {
                "original": {
                    "generated_samples": 2,
                    "generated_frames": 0,
                    "nonempty_output_count": 2,
                },
                "orbitquant": {
                    "generated_samples": 2,
                    "generated_frames": 0,
                    "nonempty_output_count": 2,
                },
            },
        },
    }

    card = render_model_card(manifest, benchmark_summary=benchmark_summary)

    assert "## Native Validation Evidence" in card
    assert "| Comparison matrix | `assets/image_generation_comparison_matrix.webp` |" in card
    assert "| Paired prompt/seed count | `2` |" in card
    assert "| BF16 source generated samples | `2` |" in card
    assert "| OrbitQuant nonempty outputs | `2` |" in card
    assert "Detailed per-sample generation records are retained outside" in card
    assert "paired_prompt_seed_keys" not in card
    assert "original.metrics.jsonl" not in card


def test_model_card_renders_observed_quality_warning_from_benchmark_summary():
    manifest = _manifest_for_model("Tongyi-MAI/Z-Image-Turbo", bits=(2, 3))
    observed_quality = (
        "The OrbitQuant W2A3 outputs show severe visual collapse across all ten "
        "native comparison prompts. Use W3A3 or W4A4 for this model."
    )

    card = render_model_card(
        manifest,
        benchmark_summary={"observed_quality": observed_quality},
    )

    assert "## Observed Quality" in card
    assert f"**Warning:** {observed_quality}" in card


def test_model_card_omits_observed_quality_without_a_nonempty_string():
    manifest = _manifest_for_model("Tongyi-MAI/Z-Image-Turbo", bits=(2, 3))

    for benchmark_summary in (None, {}, {"observed_quality": "  "}):
        card = render_model_card(manifest, benchmark_summary=benchmark_summary)

        assert "## Observed Quality" not in card


def test_model_card_renders_imported_geneval_release_metrics():
    manifest = _manifest_for_model("black-forest-labs/FLUX.1-schnell")
    benchmark_summary = {
        "metrics": {
            "original": {
                "latest": {
                    "metrics": {
                        "geneval_overall": 0.74,
                        "geneval_per_task_single_object": 0.9,
                        "wall_time_seconds": 12.0,
                    }
                }
            },
            "orbitquant": {
                "latest": {
                    "metrics": {
                        "geneval_overall": 0.71,
                        "geneval_per_task_single_object": 0.88,
                        "wall_time_seconds": 8.5,
                    }
                }
            },
        }
    }

    card = render_model_card(manifest, benchmark_summary=benchmark_summary)

    assert "Release-grade GenEval metrics: included below." in card
    assert "Release-grade GenEval metrics: not included" not in card
    assert "### Release-Grade GenEval Metrics" in card
    assert "GenEval `geneval_overall` follows upstream GenEval semantics" in card
    assert "| `geneval_overall` | `0.74` | `0.71` |" in card
    assert "| `geneval_per_task_single_object` | `0.9` | `0.88` |" in card
    assert "wall_time_seconds" not in card


def test_model_card_renders_imported_vbench_release_metrics():
    manifest = _manifest_for_model("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", bits=(4, 6))
    benchmark_summary = {
        "metrics": {
            "original": {
                "latest": {
                    "metrics": {
                        "vbench_subject_consistency": 0.82,
                        "vbench_overall_consistency": 0.76,
                    }
                }
            },
            "orbitquant": {
                "latest": {
                    "metrics": {
                        "vbench_subject_consistency": 0.8,
                        "vbench_overall_consistency": 0.74,
                    }
                }
            },
        }
    }

    card = render_model_card(manifest, benchmark_summary=benchmark_summary)

    assert "Release-grade VBench metrics: included below." in card
    assert "Release-grade VBench metrics: not included" not in card
    assert "### Release-Grade VBench Metrics" in card
    assert "VBench metrics follow the upstream dimension names." in card
    assert "| `vbench_subject_consistency` | `0.82` | `0.8` |" in card
    assert "| `vbench_overall_consistency` | `0.76` | `0.74` |" in card


@pytest.mark.parametrize(
    ("weight_quantizer", "activation_quantizer", "version", "codebook"),
    [
        ("stq", "lloyd_max", "0.20.0", "- Activation codebook: `lloyd_max`"),
        ("stq", "absmax_int8", "0.20.0", None),
        ("lloyd_max", "lloyd_max", "0.16.0", "- Codebook: `lloyd_max`"),
        ("lloyd_max", "absmax_int8", "0.16.0", "- Codebook: `lloyd_max`"),
    ],
)
def test_model_card_names_the_formats_and_a_release_that_reads_them(
    weight_quantizer, activation_quantizer, version, codebook
):
    manifest = replace(
        _manifest_for_model("black-forest-labs/FLUX.1-schnell"),
        weight_quantizer=weight_quantizer,
        activation_quantizer=activation_quantizer,
    )
    card = render_model_card(manifest)
    assert f'pip install "orbitquant[hf]>={version}"' in card
    assert f"- Weight quantizer: `{weight_quantizer}`" in card
    assert f"- Activation quantizer: `{activation_quantizer}`" in card
    section = card.split("## Quantization\n")[1].split("\n## ")[0]
    assert codebook in section if codebook else "odebook" not in section


@pytest.mark.parametrize("widths", [{"weight_bits": 6}, {"module_bits": {"p": 2.25}}])
def test_model_card_asks_for_a_release_that_has_the_width(widths):
    manifest = replace(
        _manifest_for_model("black-forest-labs/FLUX.1-schnell"),
        weight_quantizer="stq",
        orbitquant_version="0.99.0",
        **widths,
    )
    assert 'pip install "orbitquant[hf]>=0.99.0"' in render_model_card(manifest)


def test_model_card_links_to_headings_that_exist():
    card = render_model_card(_manifest_for_model("black-forest-labs/FLUX.1-schnell"))
    anchors = re.findall(r"blob/main/(docs/[\w./-]+)#([\w-]+)", card)
    assert anchors
    for path, anchor in anchors:
        headings = re.findall(r"^#+ (.+)$", Path(path).read_text(encoding="utf-8"), re.MULTILINE)
        assert anchor in {re.sub(r"[^\w -]", "", h).lower().replace(" ", "-") for h in headings}


def test_model_card_contains_install_command_not_workflow_log_language():
    card = render_model_card(_manifest_for_model("black-forest-labs/FLUX.1-schnell"))

    assert 'pip install "orbitquant[hf]>=' in card
    assert "git+https://github.com/iamwavecut/OrbitQuant.git" not in card
    for forbidden in (
        "reports/",
        "terminal.log",
        "run.jsonl",
        "stage_log",
        "runner logs",
        "RunPod",
        "REMOTE_STAGE",
    ):
        assert forbidden not in card


def test_model_card_lists_all_ten_complex_comparison_prompts_only_with_complete_proof():
    manifest = _manifest_for_model("black-forest-labs/FLUX.1-schnell")
    prompt_ids = [
        "simple-object",
        "two-object-composition",
        "counting",
        "color-binding",
        "spatial-relationship",
        "long-prompt",
        "english-text-rendering",
        "cyrillic-text-rendering",
        "style-heavy",
        "occlusion-reflection",
    ]
    benchmark_summary = {
        "native_smoke": {
            "paired_prompt_seed_count": 10,
            "paired_prompt_seed_keys": [
                ["flux1-schnell-native", "0", prompt_id] for prompt_id in prompt_ids
            ],
        }
    }

    card = render_model_card(manifest, benchmark_summary=benchmark_summary)

    assert "## Comparison Prompt Set" in card
    assert "`image_visual_v2`" in card
    assert "01 Fine-detail astrolabe" in card
    assert "10 Chinese typography, reflection, occlusion" in card
    assert "КВАНТОВАЯ ОРБИТА; МОСКВА 2049; КВАНТОВАНИЕ" in card
    assert "量子の軌道; 東京の未来" in card
    assert "量子轨道; 未来之城" in card
    assert "<summary>Exact comparison prompts</summary>" in card


def test_model_card_embeds_only_promoted_comparison_matrix_assets():
    card = render_model_card(_manifest_for_model("black-forest-labs/FLUX.1-schnell"))

    matrix = "assets/image_generation_comparison_matrix.webp"
    single_sample = "assets/original_vs_orbitquant_seed0.webp"

    assert f"![{matrix}]({matrix})" in card
    assert f"![{single_sample}]({single_sample})" not in card
    assert "reports/native" not in card


def test_model_card_embeds_only_one_comparison_matrix_asset():
    card = render_model_card(
        _manifest_for_model(
            "black-forest-labs/FLUX.1-schnell",
            checksums={
                "assets/image_generation_comparison_matrix.webp": "0" * 64,
                "assets/video_generation_comparison_matrix.webp": "1" * 64,
            },
        )
    )

    assert (
        "![assets/image_generation_comparison_matrix.webp]"
        "(assets/image_generation_comparison_matrix.webp)"
    ) in card
    assert "![assets/video_generation_comparison_matrix.webp]" not in card


def test_model_card_reports_non_default_adaln_group_size():
    config = OrbitQuantConfig(
        weight_bits=4,
        activation_bits=4,
        target_policy="flux",
        adaln_group_size=32,
    )
    manifest = OrbitQuantManifest.from_config(
        config,
        source_model_id="black-forest-labs/FLUX.1-schnell",
        source_revision="abc123",
        source_license="apache-2.0",
        quantized_modules=["transformer_blocks.0.attn.to_q"],
        adaln_modules=["transformer_blocks.0.norm1.linear"],
        skipped_modules=["proj_out"],
        checksums={"assets/image_generation_comparison_matrix.webp": "0" * 64},
    )

    card = render_model_card(manifest)

    assert "- AdaLN policy: `int4_rtn_group32_bf16_activation`" in card
    assert "- AdaLN group size: `32`" in card
    assert "- AdaLN group-size note: non-paper-default setting." in card


def test_model_card_ignores_contact_sheets_for_published_artifacts():
    contact_sheet = "assets/flux1_schnell_contact_sheet.webp"
    single_sample = "assets/original_vs_orbitquant_seed0.webp"
    card = render_model_card(
        _manifest_for_model(
            "black-forest-labs/FLUX.1-schnell",
            checksums={
                single_sample: "0" * 64,
                contact_sheet: "1" * 64,
            },
        )
    )

    assert "Validation status: comparison asset missing" in card
    assert "This artifact does not include a generation comparison matrix." in card
    assert f"![{contact_sheet}]({contact_sheet})" not in card
    assert f"![{single_sample}]({single_sample})" not in card


def test_model_card_marks_missing_promoted_comparison_assets_without_logs():
    card = render_model_card(
        _manifest_for_model(
            "black-forest-labs/FLUX.1-schnell",
            checksums={
                "assets/terminal.log": "0" * 64,
                "assets/run.jsonl": "1" * 64,
                "assets/nested/debug_generation_comparison_matrix.webp": "2" * 64,
                "reports/native/stage_log/image_generation_comparison_matrix.webp": "2" * 64,
            },
            quantization_staging_mode="REMOTE_STAGE",
        )
    )

    assert "Validation status: comparison asset missing" in card
    assert "does not include a generation comparison matrix" in card
    for forbidden in (
        "reports/",
        "terminal.log",
        "run.jsonl",
        "debug_generation_comparison_matrix.webp",
        "stage_log",
        "runner logs",
        "RunPod",
        "REMOTE_STAGE",
    ):
        assert forbidden not in card


def test_model_card_uses_flux2_native_code_example():
    card = render_model_card(_manifest_for_model("black-forest-labs/FLUX.2-klein-4B"))

    assert "load_quantized_pipeline_from_artifact" in card
    assert "Flux2KleinPipeline.from_pretrained" not in card
    assert "height=1024" in card
    assert "width=1024" in card
    assert "num_inference_steps=4" in card
    assert "guidance_scale=1.0" in card
    assert "| Pipeline | `Flux2KleinPipeline` |" in card
    assert "| Resolution | `1024x1024` |" in card
    assert "| Guidance scale | `1.0` |" in card
    assert "| Scope | extra target; not an OrbitQuant paper reproduction model |" in card
    assert "Release-grade paper metrics: not applicable to this extra target." in card


def test_model_card_uses_flux1_schnell_native_code_example():
    card = render_model_card(_manifest_for_model("black-forest-labs/FLUX.1-schnell"))

    assert "load_quantized_pipeline_from_artifact" in card
    assert "FluxPipeline.from_pretrained" not in card
    assert "height=1024" in card
    assert "width=1024" in card
    assert "num_inference_steps=4" in card
    assert "guidance_scale=0.0" in card
    assert "| Pipeline | `FluxPipeline` |" in card
    assert "| Inference steps | `4` |" in card
    assert "| Guidance scale | `0.0` |" in card
    assert "| Scope | paper image target |" in card
    assert "Release-grade GenEval metrics: not included in this artifact." in card


def test_model_card_uses_z_image_native_code_example():
    card = render_model_card(_manifest_for_model("Tongyi-MAI/Z-Image-Turbo"))

    assert "load_quantized_pipeline_from_artifact" in card
    assert "ZImagePipeline.from_pretrained" not in card
    assert "height=1024" in card
    assert "width=1024" in card
    assert "num_inference_steps=10" in card
    assert "guidance_scale=0.0" in card
    assert "| Pipeline | `ZImagePipeline` |" in card
    assert "| Inference steps | `10` |" in card
    assert "| Guidance scale | `0.0` |" in card
    assert "| Scope | paper image target |" in card
    assert "Release-grade GenEval metrics: not included in this artifact." in card


def test_model_card_uses_wan_native_code_example():
    card = render_model_card(
        _manifest_for_model("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", bits=(4, 6))
    )

    assert "from diffusers.utils import export_to_video" in card
    assert "load_quantized_pipeline_from_artifact" in card
    assert "WanPipeline.from_pretrained" not in card
    assert "height=480" in card
    assert "width=832" in card
    assert "num_frames=81" in card
    assert "num_inference_steps=50" in card
    assert "guidance_scale=5.0" in card
    assert "| Pipeline | `WanPipeline` |" in card
    assert "| Resolution | `832x480` |" in card
    assert "| Frames | `81` |" in card
    assert "| Export FPS | `16` |" in card
    assert "| Scope | paper video target |" in card
    assert "Release-grade VBench metrics: not included in this artifact." in card
