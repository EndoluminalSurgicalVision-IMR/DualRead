"""Measure the overhead of one replay on a single CUDA device.

Adapted from the experiment timer. The sampling, preprocessing, CUDA
synchronization and timed sections follow the seed-43 experiment.
This entry point reads the published safetensors and reports aggregate
timings. It omits the auxiliary timing runs and individual generations.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from dualread import reader
from infer import load_reader
from experiment.scripts import extract_natural_visual_features as qwen
from experiment.medgemma_probe import extract_dualread_features_medgemma as medgemma

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
DEV = "cuda"
sys.path.insert(0, str(EXP))

SAMPLE_SEED = 20261027
N_SAMPLE = 200
TEST_MANIFEST = EXP / "manifests/slake_test.jsonl"
VAL_MANIFEST = EXP / "manifests/slake_validation.jsonl"
PROMPT_PATH = EXP / "configs/prompts/shared_prompt.jinja"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sample():
    test, val = read_jsonl(TEST_MANIFEST), read_jsonl(VAL_MANIFEST)
    ids = sorted(random.Random(SAMPLE_SEED).sample(range(len(test)), N_SAMPLE))
    warm = random.Random(SAMPLE_SEED + 1).sample(range(len(val)), 16)[:5]
    return [val[i] for i in warm], [test[i] for i in ids]


class Bench:
    def __init__(self, args):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.args = args
        self.dr, meta = load_reader(args.checkpoint / "seed-43")
        self.dr.to(DEV)
        self.family = "qwen" if meta["backbone"] == "qwen" else "gemma3"
        self.ext = qwen if self.family == "qwen" else medgemma
        self.portable = reader
        torch.set_num_threads(1)
        self.prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()
        model_path = args.checkpoint / "seed-43" / "actor"
        if not (model_path / "config.json").exists():
            raise SystemExit(f"missing model {model_path}")
        from src.data.image_processing import MAX_PIXELS, MIN_PIXELS

        t0 = time.perf_counter()
        if self.family == "qwen":
            self.processor = AutoProcessor.from_pretrained(model_path, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        else:
            self.processor = AutoProcessor.from_pretrained(model_path, use_fast=False)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - t0
        self.static_allocated = torch.cuda.memory_allocated()
        if self.family == "gemma3" and self.model.config.model_type != "gemma3":
            raise SystemExit("expected gemma3")
        eos = self.model.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos or [])
        tid = self.processor.tokenizer.eos_token_id
        if tid is not None and tid not in self.eos:
            self.eos.append(tid)
        self.pad = self.processor.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.eos[0]

        iid = getattr(self.model.config, "image_token_id", None)
        self.image_token_id = int(iid if iid is not None else self.model.config.image_token_index)

    def clock(self) -> float:
        self.torch.cuda.synchronize()
        return time.perf_counter()

    def reset_peak(self) -> None:
        self.torch.cuda.synchronize()
        self.torch.cuda.reset_peak_memory_stats()

    def peak(self) -> dict:
        t = self.torch
        t.cuda.synchronize()
        return dict(peak_allocated=int(t.cuda.max_memory_allocated()), peak_reserved=int(t.cuda.max_memory_reserved()))

    def count_tokens(self, row_ids: list[int]) -> tuple[int, int]:
        """(decode steps incl. terminal EOS, content tokens excl. EOS/pad)."""
        for i, tok in enumerate(row_ids):
            if tok in self.eos:
                return i + 1, i
            if tok == self.pad and self.pad not in self.eos:
                return i, i
        return len(row_ids), len(row_ids)

    def image_path(self, rec: dict) -> Path:
        return ROOT / rec["image_path"]

    def single_inputs(self, rec: dict):
        """Exactly the extractor / greedy-answer preprocessing (batch 1)."""
        question = f"{self.prompt}\n\nQuestion: {rec['question_raw']}"
        if self.family == "qwen":
            from qwen_vl_utils import process_vision_info
            messages = [{"role": "user", "content": [
                {"type": "image", "image": str(self.image_path(rec))},
                {"type": "text", "text": question}]}]
            rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            return self.processor(text=[rendered], images=image_inputs, videos=video_inputs,
                                  return_tensors="pt", padding=True).to(DEV)
        from PIL import Image
        with Image.open(self.image_path(rec)) as source:
            image = source.convert("RGB")
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": question}]}]
            rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return self.processor(text=[rendered], images=[image], return_tensors="pt", padding=True).to(DEV)


    def heads(self, prompt_state, answer_close, answer_mean, visual_mean, visual_attn):
        r = self.dr
        logit = r.state(((answer_close - r.state_mean) / r.state_scale)[None]).squeeze()
        block = torch.cat([visual_mean, visual_attn, answer_mean * visual_attn, (answer_mean - visual_attn).abs()])
        logit = logit + r.visual(((block - r.visual_mean) / r.visual_scale)[None]).squeeze()
        per = torch.sigmoid(logit / r.post_temperature)
        psr = torch.sigmoid(r.pik(prompt_state[None]).squeeze() / r.pik_temperature)
        return torch.stack([per, psr, r._fuse(psr, per)])

    def run_greedy_dualread(self, rec: dict) -> dict:
        torch = self.torch
        out = dict(qa_id=rec["qa_id"])
        t0 = self.clock()
        inputs = self.single_inputs(rec)
        t1 = self.clock()
        out["t_preprocess"] = t1 - t0
        prompt_length = int(inputs["input_ids"].shape[1])
        out["prompt_tokens"] = prompt_length
        out["image_tokens"] = int((inputs["input_ids"][0] == self.image_token_id).sum().item())

        # (i) greedy generation -- exact extractor call
        self.reset_peak()
        t0 = self.clock()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.args.max_new_tokens,
                                            do_sample=False, num_return_sequences=1)
        t1 = self.clock()
        out["t_greedy"] = t1 - t0
        out["mem_greedy"] = self.peak()
        generated_ids = generated[0, prompt_length:].tolist()
        out["greedy_decode_steps"], out["greedy_content_tokens"] = self.count_tokens(generated_ids)
        if self.family == "qwen":
            raw = self.processor.decode(generated_ids, skip_special_tokens=True)
        else:
            raw = self.processor.decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        from src.data.parser import parse_output
        parsed = parse_output(raw)
        out["parsed_answer"] = parsed.answer
        out["answer_valid"] = bool(parsed.answer_valid)
        out["raw_completion"] = raw

        # (ii) DualRead minimal: one replay + pooled states + heads
        self.reset_peak()
        td0 = self.clock()
        boundary = self.ext.answer_boundaries(self.processor.tokenizer, generated_ids)
        stop = int(boundary["prefix_stop"])
        full_ids = torch.cat([inputs["input_ids"][0], generated[0, prompt_length:][:stop]], dim=0)[None, :]
        replay = {"input_ids": full_ids, "attention_mask": torch.ones_like(full_ids), "use_cache": False}
        if self.family == "qwen":
            for k in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
                if inputs.get(k) is not None:
                    replay[k] = inputs[k]
        else:
            tt = inputs["token_type_ids"]
            replay["token_type_ids"] = torch.cat([tt, torch.zeros((1, stop), dtype=tt.dtype, device=DEV)], dim=1)
            replay["pixel_values"] = inputs["pixel_values"]
            replay["return_dict"] = True
        td1 = self.clock()
        with torch.inference_mode():
            hidden = self.model.model(**replay).last_hidden_state[0]
        td2 = self.clock()
        with torch.inference_mode():
            ans_pos = torch.as_tensor([prompt_length + i for i in boundary["answer_indices"]], device=DEV)
            answer_states = hidden.index_select(0, ans_pos).float()
            answer_mean = answer_states.mean(dim=0)
            answer_close = hidden[prompt_length + int(boundary["close_index"])].float()
            visual_states = hidden[full_ids[0] == self.image_token_id].float()
            if self.family == "qwen":
                visual_mean = visual_states.mean(dim=0)
                visual_attn = self.ext.normalized_attention_pool(torch, answer_mean, visual_states, 0.1)
            else:
                answer_mean, visual_mean, visual_attn = self.portable.pool_answer_visual_states(
                    answer_states, visual_states, temperature=0.1)
            prompt_state = hidden[prompt_length - 1].float()
        td3 = self.clock()
        with torch.inference_mode():
            scores = self.heads(prompt_state, answer_close, answer_mean, visual_mean, visual_attn)
            scores_cpu = scores.float().cpu().tolist()
        td4 = self.clock()
        out.update(t_dr_setup=td1 - td0, t_dr_replay=td2 - td1, t_dr_pool=td3 - td2, t_dr_heads=td4 - td3,
                   t_dualread_minimal=td4 - td0, mem_dualread=self.peak(),
                   replay_tokens=int(full_ids.shape[1]), replay_generated_prefix=stop,
                   boundary_valid=bool(boundary["valid"]), decoder_stats_in_minimal=False,
                   p_visual=scores_cpu[0], psr=scores_cpu[1], dualread=scores_cpu[2])
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="collection containing seed-43")
    args = parser.parse_args()
    args.max_new_tokens = 256
    warmup, records = sample()
    bench = Bench(args)
    for row in warmup:
        bench.run_greedy_dualread(row)
    results = [bench.run_greedy_dualread(row) for row in records]
    t = sum(x["t_greedy"] for x in results) / len(results)
    tau = sum(x["t_dualread_minimal"] for x in results) / len(results)
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(0), n=len(results), warmup=len(warmup),
                          mean_generation_s=t, mean_replay_s=tau, overhead_percent=100*tau/t), indent=2))


if __name__ == "__main__":
    main()
