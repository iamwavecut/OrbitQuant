"""Convert a chat model to 2, 3 or 4 bits with calibration on its own answers, and measure the loss.

    python examples/calibrate_language_model.py Qwen/Qwen3-0.6B ./qwen3-0.6b-2bit --bits 2

For models with Llama's block structure (Llama, Qwen, Mistral, SmolLM and others) that fit on one
CUDA GPU. The model first answers the prompts. Most answers calibrate the codes, the others only
judge them. The probabilities of the original for the judged answers stay in host memory: up to
10 GB for 64 answers and a vocabulary of 150,000 tokens. The result loads with
``AutoModelForCausalLM.from_pretrained`` after ``import orbitquant``."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from orbitquant import OrbitQuantConfig, quantize_model
from orbitquant.calibration import round_blocks
from orbitquant.gptq import load_rounded_codes

# The projections of one block in the order in which it runs them. One list reads one input.
STAGES = [
    ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    ["self_attn.o_proj"],
    ["mlp.gate_proj", "mlp.up_proj"],
    ["mlp.down_proj"],
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--bits", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument(
        "--prompts",
        type=Path,
        help="text file with one prompt per line, of the kind the model will get "
        "(default: HuggingFaceH4/ultrachat_200k, needs the `datasets` package)",
    )
    parser.add_argument("--calibration", type=int, default=192, help="answers for the codes")
    parser.add_argument("--held-out", type=int, default=64, help="answers for the measurement")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch", type=int, default=32, help="answers generated together")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.calibration, args.held_out, args.max_new_tokens, args.batch) < 1:
        parser.error("counts must be positive")
    return args


def read_prompts(path, count):
    if path is not None:
        prompts = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    else:
        from datasets import load_dataset

        rows = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True)
        prompts = []
        for row in rows:
            if 20 < len(row["prompt"]) < 1200:
                prompts.append(row["prompt"])
            if len(prompts) == count:
                break
    if len(prompts) < count:
        raise SystemExit(f"{count} prompts are necessary, {len(prompts)} found")
    return prompts[:count]


@torch.no_grad()
def answer(model, tokenizer, prompts, args):
    """Token ids of every prompt with its answer, and the length of the prompt."""
    rows = []
    for first in range(0, len(prompts), args.batch):
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            for prompt in prompts[first : first + args.batch]
        ]
        batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        batch = batch.to(model.device)
        output = model.generate(
            **batch, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.8, top_k=0
        )
        width = batch.input_ids.shape[1]
        for ids, mask in zip(output, batch.attention_mask, strict=True):
            prompt, reply = ids[:width][mask == 1], ids[width:]
            stop = torch.isin(reply, torch.tensor(stop_tokens(model), device=reply.device))
            if stop.any():
                reply = reply[: stop.nonzero()[0].item() + 1]
            rows.append((torch.cat([prompt, reply]), len(prompt)))
        print(f"{len(rows)} of {len(prompts)} answers", flush=True)
    return rows


def stop_tokens(model):
    stop = model.generation_config.eos_token_id
    return [stop] if isinstance(stop, int) else list(stop or [])


@torch.no_grad()
def log_probabilities(model, rows):
    """Those of every token of the answers, one text after another."""
    for ids, start in rows:
        logits = model(input_ids=ids[None], use_cache=False).logits[0, start - 1 : -1]
        yield logits.float().log_softmax(-1)


def judge(model, rows, reference):
    """KL divergence from the original for every text, and the share of equal first choices."""
    divergence, same = [], []
    for kept, q in zip(reference, log_probabilities(model, rows), strict=True):
        p = kept.to(q.device).float()
        divergence.append((p.exp() * (p - q)).sum().item())
        same.append((p.argmax(-1) == q.argmax(-1)).sum().item())
    return torch.tensor(divergence), sum(same) / sum(len(p) for p in reference)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    blocks = [f"model.layers.{i}" for i in range(model.config.num_hidden_layers)]
    for name in (f"{blocks[0]}.{member}" for stage in STAGES for member in stage):
        try:
            model.get_submodule(name)
        except AttributeError:
            raise SystemExit(f"{args.model} has no {name}: adapt STAGES to its blocks") from None

    prompts = read_prompts(args.prompts, args.calibration + args.held_out)
    rows = answer(model, tokenizer, prompts, args)
    held_out = rows[args.calibration :]
    reference = [p.half().cpu() for p in log_probabilities(model, held_out)]

    config = OrbitQuantConfig(
        weight_bits=args.bits,
        activation_bits=8,
        target_policy="universal",
        modules_to_convert=["model.layers.*"],
        lowbit_boundary_protection=0,  # every block gets the same width
        lowbit_interior_protection=False,
    )
    batches = [{"input_ids": ids[None]} for ids, _ in rows[: args.calibration]]
    codes = round_blocks(model, blocks, STAGES, batches, config)
    quantize_model(model, config)  # codes without calibration
    before, same_before = judge(model, held_out, reference)
    load_rounded_codes(model, codes)
    after, same_after = judge(model, held_out, reference)

    tokens = sum(len(p) for p in reference)
    pick = torch.randint(len(held_out), (4000, len(held_out)))
    ratios = after[pick].sum(1) / before[pick].sum(1)
    low, high = ratios.quantile(torch.tensor([0.025, 0.975])).tolist()
    print(f"KL divergence from the original, nats per token of {len(held_out)} other answers:")
    print(f"  no calibration {before.sum() / tokens:.4f}, same first choice {same_before:.1%}")
    print(f"  calibrated     {after.sum() / tokens:.4f}, same first choice {same_after:.1%}")
    print(f"  ratio {after.sum() / before.sum():.3f}, 95% interval {low:.3f} to {high:.3f}")
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"saved to {args.output}, loads after `import orbitquant`")


if __name__ == "__main__":
    main()
