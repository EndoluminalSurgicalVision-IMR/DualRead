"""Single-image inference and paired CCG evaluation with released DualRead checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import load_file

from dualread.reader import DualRead, FeatureBatch, TokenPositions, extract_features
from experiment.src.data.correct_v2 import correct_v2
from experiment.src.data.image_processing import MIN_PIXELS, MAX_PIXELS
from experiment.src.data.parser import parse_output
from experiment.scripts.extract_natural_visual_features import answer_boundaries as qwen_bounds
from experiment.medgemma_probe.extract_dualread_features_medgemma import answer_boundaries as gemma_bounds

PROMPT = (Path(__file__).parent / "experiment/configs/prompts/shared_prompt.jinja").read_text().strip()


DEFAULT = "two_branch"
LEGACY = "legacy_with_decoder_stats"
VARIANTS = (DEFAULT, LEGACY)


def add_variant(parser):
    parser.add_argument("--variant", choices=VARIANTS, default=DEFAULT,
                        help="Use two_branch (default) or opt in to the earlier decoder residual")


def get_checkpoint(root, repo_id, seed, variant=DEFAULT, revision=None):
    sub = f"seed-{seed}"
    if repo_id:
        from huggingface_hub import snapshot_download
        paths = [f"{sub}/actor/*", f"{sub}/reader.json", f"{sub}/reader.safetensors"]
        if variant == LEGACY:
            paths.append(f"{sub}/legacy/*")
        root = Path(snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=paths))
    return Path(root) / sub


def load_reader(folder, variant=DEFAULT):
    if variant == LEGACY:
        from dualread.legacy import load_legacy_reader
        return load_legacy_reader(Path(folder))
    if variant != DEFAULT:
        raise ValueError(f"Unknown reader variant {variant}")
    folder = Path(folder)
    meta = json.loads((folder / "reader.json").read_text())
    meta.setdefault("variant", DEFAULT)
    if meta["variant"] != DEFAULT or meta.get("include_decoder_stats", False):
        raise ValueError("Expected a two-branch reader in the seed directory")
    if meta["format"] != "dualread-v1" or meta["backbone"] not in ("qwen", "medgemma"):
        raise ValueError("Unsupported release")
    if folder.name != f"seed-{meta['seed']}":
        raise ValueError("Reader seed does not match its directory")
    weights = folder / "reader.safetensors"
    for path, field in [(weights, "reader_sha256"), (folder / "actor/config.json", "actor_config_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta[field]:
            raise ValueError(f"Checksum mismatch for {path}")
    reader = DualRead(meta["hidden_size"])
    reader.load_state_dict(load_file(str(weights)), strict=True)
    return reader.eval(), meta


def processor_for(path, kind):
    from transformers import AutoProcessor
    opts = dict(min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS) if kind == "qwen" else dict(use_fast=False)
    return AutoProcessor.from_pretrained(path, local_files_only=True, **opts)


def prepare(processor, kind, image, question):
    from PIL import Image
    with Image.open(image) as src:
        rgb = src.convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": rgb},
        {"type": "text", "text": f"{PROMPT}\n\nQuestion: {question}"},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if kind == "qwen":
        from qwen_vl_utils import process_vision_info
        images, videos = process_vision_info(messages)
        return processor(text=[text], images=images, videos=videos, return_tensors="pt", padding=True)
    return processor(text=[text], images=[rgb], return_tensors="pt", padding=True)


def replay_inputs(inputs, generated, bounds, kind):
    prompt = inputs["input_ids"]
    n = prompt.size(1)
    stop = n + bounds["prefix_stop"]
    full = generated[:, :stop]
    if not torch.equal(full[:, :n], prompt) or stop > generated.size(1):
        raise ValueError("Generated sequence does not contain the complete replay prefix")
    kwargs = dict(input_ids=full, attention_mask=torch.ones_like(full),
                  pixel_values=inputs["pixel_values"], use_cache=False, return_dict=True)
    if kind == "qwen":
        kwargs["image_grid_thw"] = inputs["image_grid_thw"]
    else:
        types = inputs["token_type_ids"]
        kwargs["token_type_ids"] = torch.cat([types, types.new_zeros((1, stop - n))], dim=1)
    return kwargs


def legacy_features(model, hidden, positions, bounds, input_ids):
    """Match the archived answer-token projection in both feature extractors."""
    from experiment.dualread_portable import decoder_statistics, extract_sample_features

    index = torch.as_tensor(positions.answer_tokens, dtype=torch.long, device=hidden.device)
    if index.numel() == 0 or index.min().item() < 1:
        raise ValueError("Expected answer positions with a preceding token")
    logits = model.lm_head(hidden.index_select(0, index - 1))
    stats = decoder_statistics(
        logits, input_ids.index_select(0, index),
        reasoning_token_count=bounds["reasoning_count"],
        generated_prefix_token_count=bounds["prefix_stop"],
        answer_format_valid=bounds["valid"],
    )
    return extract_sample_features(hidden, positions, decoder_stats=stats, attention_temperature=0.1)


def score_sample(reader, sample, variant=DEFAULT):
    if variant == LEGACY:
        from experiment.dualread_portable import collate_samples
        # Only feature tensors are used at inference. The batch schema also requires a target and ID.
        batch = collate_samples([sample], targets=[0], image_ids=["inference"])
    elif variant == DEFAULT:
        batch = FeatureBatch.stack([sample])
    else:
        raise ValueError(f"Unknown reader variant {variant}")
    return reader.predict(batch)


class FrozenActor:
    variant = DEFAULT

    def __init__(self, path, kind, device, variant=DEFAULT):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown reader variant {variant}")
        self.variant = variant
        from transformers import AutoModelForImageTextToText
        self.kind = kind
        self.device = device
        self.processor = processor_for(path, self.kind)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
            use_safetensors=True,
        ).to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def read(self, image, question):
        inputs = prepare(self.processor, self.kind, image, question).to(self.device)
        n = inputs["input_ids"].shape[1]
        generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=256,
                                        num_return_sequences=1)
        ids = generated[0, n:].tolist()
        if not ids:
            raise RuntimeError("No response tokens")
        text = self.processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        parsed = parse_output(text)
        bounds_fn = qwen_bounds if self.kind == "qwen" else gemma_bounds
        bounds = bounds_fn(self.processor.tokenizer, ids)
        kwargs = replay_inputs(inputs, generated, bounds, self.kind)
        hidden = self.model.model(**kwargs).last_hidden_state[0]
        config = self.model.config
        token = config.image_token_id if self.kind == "qwen" else config.image_token_index
        positions = TokenPositions(
            prompt_last=n - 1, answer_close=n + bounds["close_index"],
            answer_tokens=[n + i for i in bounds["answer_indices"]],
            image_tokens=torch.where(kwargs["input_ids"][0] == token)[0].tolist(),
        )
        if self.variant == LEGACY:
            sample = legacy_features(self.model, hidden, positions, bounds, kwargs["input_ids"][0])
        else:
            sample = extract_features(hidden, positions, attention_temperature=0.1)
        return parsed, text, bounds, sample


class Predictor(FrozenActor):
    def __init__(self, folder, device, variant=DEFAULT):
        folder = Path(folder)
        self.reader, self.meta = load_reader(folder, variant)
        super().__init__(folder / "actor", self.meta["backbone"], device, variant)
        if self.model.config.text_config.hidden_size != self.reader.hidden_size:
            raise ValueError("Actor and reader dimensions differ")

    def predict(self, image, question):
        parsed, text, bounds, sample = self.read(image, question)
        result = score_sample(self.reader, sample, self.variant)
        return {"variant": self.variant, "answer": parsed.answer, "answer_valid": parsed.answer_valid,
                "span_valid": bounds["valid"], "response": text,
                "psr": float(result["pik"][0]), "per": float(result["p_visual"][0]),
                "dualread": float(result["dualread"][0])}


def run_pairs(predictor, src, output, root):
    from dualread.ccg import summarize
    grouped = {}
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["pair_qa_id"]
        group = grouped.setdefault(key, {})
        side = row["qa_id"].rsplit("::", 1)[-1]
        if side not in ("real", "hard") or side in group:
            raise ValueError(f"Invalid pairing for {key}")
        group[side] = row
    results = []
    with output.open("x", encoding="utf-8") as stream:
        for key, pair in grouped.items():
            real, hard = pair["real"], pair["hard"]
            kind = real["answer_type"]
            if (real["question_norm"] != hard["question_norm"] or kind != hard["answer_type"]
                    or real["image_id"] == hard["image_id"]
                    or correct_v2(real["gold_raw"], hard["gold_raw"], kind)):
                raise ValueError(f"Ineligible pair {key}")
            record = dict(variant=predictor.variant, pair_qa_id=key, source_id=real["image_id"], donor_id=hard["image_id"],
                          answer_type=kind)
            for tag, r in [("real", real), ("hn", hard)]:
                pred = predictor.predict(root / r["image_path"], real["question_raw"])
                ans = pred["answer"] if pred["answer_valid"] else None
                record["answer_" + tag] = ans
                record["z_" + tag] = correct_v2(ans, r["gold_raw"], kind)
                record["c_" + tag] = pred["dualread"]
            results.append(record)
            print(json.dumps(record), file=stream, flush=True)
    return dict(variant=predictor.variant, **summarize(results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path, help="Root containing seed-17, seed-29, seed-43")
    group.add_argument("--repo-id", help="Hugging Face repository ID")
    add_variant(p)
    p.add_argument("--revision", help="Hub commit hash or tag for --repo-id")
    p.add_argument("--seed", type=int, choices=[17, 29, 43], default=43)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path)
    mode.add_argument("--pairs", type=Path, help="Paired manifest for a single domain")
    p.add_argument("--question")
    p.add_argument("--output", type=Path, help="Fresh paired prediction JSONL")
    p.add_argument("--data-root", type=Path, default=Path("."))
    args = p.parse_args()
    if (args.image and not args.question) or (args.pairs and not args.output):
        p.error("Use --image with --question, or --pairs with --output")
    if args.revision and not args.repo_id:
        p.error("--revision requires --repo-id")
    folder = get_checkpoint(args.checkpoint, args.repo_id, args.seed, args.variant, args.revision)
    model = Predictor(folder, args.device, args.variant)
    result = (run_pairs(model, args.pairs, args.output, args.data_root) if args.pairs
              else model.predict(args.image, args.question))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
