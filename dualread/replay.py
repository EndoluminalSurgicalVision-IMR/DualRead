"""Score one split of cached natural-state features with an exported reader."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dualread.reader import FeatureBatch
from infer import DEFAULT, LEGACY, add_variant, load_reader
from experiment.src.evaluation.metrics import auroc, brier
from experiment.scripts.compare_locked_reliability_systems import tie_aware_aurc


def read_chunks(folder, names):
    """Keep the QA keys to align prompt and answer features across independent shards."""
    keys, arrays = [], defaultdict(list)
    for path in sorted(folder.glob("shard*/chunk*.npz")):
        with np.load(path, allow_pickle=False) as data:
            ids = data["keys"].tolist()
            keys.extend(ids)
            for name in names:
                arr = data[name].astype(np.float32)
                if len(arr) != len(ids) or not np.isfinite(arr).all():
                    raise ValueError(f"Check {name} in {path}")
                arrays[name].append(arr)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(f"Empty cache or duplicate QA keys in {folder}")
    return keys, {k: np.concatenate(v, axis=0) for k, v in arrays.items()}


def replay(folder, features, prompt_features=None, variant=DEFAULT):
    model, meta = load_reader(folder, variant)
    qwen = meta["backbone"] == "qwen"
    if qwen != (prompt_features is not None):
        raise ValueError("Provide a separate prompt cache for Qwen only")
    fields = ["answer_close", "answer_mean", "visual_mean", "visual_attn", "z"]
    if not qwen:
        fields.append("prompt_state")
    if variant == LEGACY:
        fields.append("stats")
    keys, data = read_chunks(features, fields)
    if qwen:
        ids, prompt = read_chunks(prompt_features, ["h_real"])
        if set(ids) != set(keys):
            raise ValueError("Prompt and answer caches have different QA keys")
        index = {key: i for i, key in enumerate(ids)}
        data["prompt_state"] = prompt["h_real"][[index[key] for key in keys]]
    z = data.pop("z").reshape(-1)
    if len(z) != len(keys) or not np.isin(z, [0, 1]).all():
        raise ValueError("Expected one correctness label per QA key")
    if variant == LEGACY:
        from experiment.dualread_portable import FeatureBatch as LegacyBatch
        # The inference path only reads the states. Grouping by image is needed during fitting.
        batch = LegacyBatch(**data, targets=z, image_ids=keys)
    else:
        batch = FeatureBatch(**data)
    results = model.predict(batch)
    scores = results["dualread"].astype(np.float64)
    summary = dict(backbone=meta["backbone"], seed=meta["seed"], variant=variant,
                   reader_sha256=meta["reader_sha256"], n=len(keys), AUROC=auroc(scores, z),
                   Brier=brier(scores, z), AURC=tie_aware_aurc(scores, z))
    rows = [dict(qa_id=key, variant=variant, z=int(z[i]), psr=float(results["pik"][i]),
                 per=float(results["p_visual"][i]), dualread=float(scores[i]))
            for i, key in enumerate(keys)]
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(17, 29, 43), default=43)
    parser.add_argument("--features", type=Path, required=True, help="Split containing shard*/chunk*.npz")
    parser.add_argument("--prompt-features", type=Path, help="Matching Qwen prompt split")
    parser.add_argument("--scores", type=Path, help="Fresh JSONL file for individual scores")
    add_variant(parser)
    args = parser.parse_args()
    summary, rows = replay(args.checkpoint / f"seed-{args.seed}", args.features,
                           args.prompt_features, args.variant)
    if args.scores:
        with args.scores.open("x", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
