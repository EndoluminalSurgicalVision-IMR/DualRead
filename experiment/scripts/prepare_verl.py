"""Write the local verl input records from the English SLAKE manifests."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def prepare():
    target = EXP / "reports/overnight"
    target.mkdir(exist_ok=True, parents=True)
    smoke = EXP / "medgemma_probe/manifests"
    smoke.mkdir(exist_ok=True, parents=True)
    for split, tag, n in [("train", "train", 32), ("validation", "val", 16)]:
        source = EXP / f"manifests/slake_{split}.jsonl"
        with (target / f"verl_{tag}.jsonl").open("w", encoding="utf-8") as out, (
            smoke / f"smoke_{tag}_{n}.jsonl"
        ).open("w", encoding="utf-8") as sample:
            for i, line in enumerate(source.read_text(encoding="utf-8").splitlines()):
                r = json.loads(line)
                image = EXP.parent / r["image_path"]
                if not image.is_file():
                    raise FileNotFoundError(image)
                record = dict(prompt="<image>\n" + r["question_raw"], answer=r["gold_raw"],
                              images=[str(image.absolute())], qa_id=r["qa_id"],
                              answer_type=r["answer_type"], family=r["family"])
                print(json.dumps(record), file=out)
                if i < n:
                    print(json.dumps(record), file=sample)


if __name__ == "__main__":
    prepare()
