"""Fit the default reader on SLAKE-train. Selecting the legacy variant also fits its paired reader."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file

from dualread.reader import DualRead, FeatureBatch
from experiment.src.data.correct_v2 import correct_v2
from infer import DEFAULT, LEGACY, FrozenActor, add_variant, load_reader


def collect(actor, records, data_root):
    samples, labels, images = [], [], []
    for r in records:
        if r["split"] != "train" or not str(r["qa_id"]).startswith("slake-train-"):
            raise ValueError("Only English SLAKE-train records are eligible for fitting")
        output, _, _, sample = actor.read(data_root / r["image_path"], r["question_raw"])
        answer = output.answer if output.answer_valid else None
        labels.append(correct_v2(answer, r["gold_raw"], r["answer_type"]))
        images.append(r["image_id"])
        samples.append(sample)
    return samples, np.asarray(labels), images


def fit(actor, records, data_root, device):
    samples, labels, images = collect(actor, records, data_root)
    return DualRead.fit(FeatureBatch.stack(samples), labels, images, device=device)


def fit_and_write(folder, backbone, step, samples, labels, images, device, variant=DEFAULT):
    """Fit both readers from the same generation when the historical option is requested."""
    if variant not in (DEFAULT, LEGACY):
        raise ValueError(variant)
    if any((folder / f).exists() for f in ("reader.json", "reader.safetensors", "legacy")):
        raise FileExistsError("Use a fresh seed directory with only the actor")
    model, _ = DualRead.fit(FeatureBatch.stack(samples), labels, images, device=device)
    if variant == LEGACY:
        from experiment.dualread_portable import STAT_NAMES, DualReadConfig, collate_samples, fit_dualread
        cfg = DualReadConfig(include_decoder_stats=True)
        batch = collate_samples(samples, labels, images)
        earlier, _ = fit_dualread(batch, config=cfg, device=device)
    identity = dict(backbone=backbone, seed=int(folder.name.split("-")[1]), step=step,
                    hidden_size=model.hidden_size, pool_temperature=0.1, source="local_refit",
                    actor_config_sha256=hashlib.sha256((folder / "actor/config.json").read_bytes()).hexdigest())
    weights = folder / "reader.safetensors"
    save_file(model.cpu().state_dict(), str(weights), metadata={"format": "pt"})
    meta = dict(identity, format="dualread-v1", variant=DEFAULT, include_decoder_stats=False,
                psr_temperature=float(model.pik_temperature), per_temperature=float(model.post_temperature),
                reader_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    (folder / "reader.json").write_text(json.dumps(meta, indent=2) + "\n")
    load_reader(folder)
    if variant == LEGACY:
        sub = folder / "legacy"
        sub.mkdir()
        path = sub / "reader.safetensors"
        binding = dict(identity, variant=LEGACY, parent_reader_sha256=meta["reader_sha256"])
        header = {k: str(v) for k, v in binding.items()}
        save_file(earlier.cpu().state_dict(), str(path), metadata=dict(header, format="pt"))
        info = dict(binding, format="dualread-legacy-v1", include_decoder_stats=True,
                    stat_names=list(STAT_NAMES), fusion_visual_weight=cfg.fusion_visual_weight,
                    probability_epsilon=cfg.probability_epsilon,
                    psr_temperature=float(earlier.pik_temperature), per_temperature=float(earlier.pvisual_temperature),
                    reader_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (sub / "reader.json").write_text(json.dumps(info, indent=2) + "\n")
        load_reader(folder, LEGACY)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True, help="Fresh seed-N folder containing actor/")
    p.add_argument("--backbone", required=True, choices=["qwen", "medgemma"])
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("."))
    p.add_argument("--device", default="cuda")
    add_variant(p)
    args = p.parse_args()
    folder = args.folder
    if folder.name not in {"seed-17", "seed-29", "seed-43"}:
        p.error("Use a seed-17, seed-29 or seed-43 folder")
    weights = folder / "reader.safetensors"
    config = folder / "reader.json"
    if weights.exists() or config.exists() or (folder / "legacy").exists():
        p.error("This folder already contains a reader")
    records = [json.loads(x) for x in args.manifest.read_text().splitlines() if x.strip()]
    if len({r["qa_id"] for r in records}) != len(records):
        p.error("Duplicate qa_id")
    actor = FrozenActor(folder / "actor", args.backbone, args.device, args.variant)
    samples, labels, images = collect(actor, sorted(records, key=lambda r: r["qa_id"]), args.data_root)
    del actor
    fit_and_write(folder, args.backbone, args.step, samples, labels, images, args.device, args.variant)
    print(f"Saved {DEFAULT} reader for {folder}")
    if args.variant == LEGACY:
        print(f"Saved {LEGACY} reader for {folder}")


if __name__ == "__main__":
    main()
