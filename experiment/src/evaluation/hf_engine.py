"""HF Qwen3-VL inference engine (no vLLM needed) for Base feasibility + offline eval.

Implements the :class:`src.evaluation.run.Engine` protocol using plain
``transformers`` generation, so Phase-0 Base rollouts and re-scoring can run in the
``dualread-inference`` env before the vLLM/verl backend exists. Greedy decoding (temp 0) for
eval; temperature-1.0 / top-p-1.0 sampling with ``num_return_sequences`` for G=8
Base rollouts. Uses the shared image contract (min/max pixels) and the shared
elicitation prompt.

Attention kernel is frozen to SDPA by default (: FA2 is not a
scientific variable; do not mix kernels across methods without disclosure).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..data.image_processing import MAX_PIXELS, MIN_PIXELS
from .run import GeneratedCompletion, RecordLike, record_get

_DEFAULT_PROMPT = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "shared_prompt.jinja"


class HFQwen3VLEngine:
    def __init__(self, model_path: str, repo_root: str, *, device: str = "cuda",
                 attn_implementation: str = "sdpa", prompt_path: str | None = None,
                 min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        torch.set_num_threads(1)
        self.torch = torch
        self.device = device
        self.repo_root = repo_root
        self.processor = AutoProcessor.from_pretrained(
            model_path, min_pixels=min_pixels, max_pixels=max_pixels)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation=attn_implementation,
        ).to(device).eval()
        p = Path(prompt_path) if prompt_path else _DEFAULT_PROMPT
        self.instruction = p.read_text(encoding="utf-8").strip()

    def _messages(self, record: RecordLike) -> list:
        text = f"{self.instruction}\n\nQuestion: {record_get(record, 'question_raw')}"
        omit_image = bool(record.get("omit_image", False)) if isinstance(record, Mapping) else False
        content = []
        if not omit_image:
            img = os.path.join(self.repo_root, record_get(record, "image_path"))
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": text})
        return [{"role": "user", "content": content}]

    def generate_one(self, record: RecordLike, *, n: int = 1, greedy: bool = True,
                     max_new_tokens: int = 256, temperature: float = 1.0,
                     top_p: float = 1.0, seed: int | None = None) -> list[str]:
        from qwen_vl_utils import process_vision_info

        if seed is not None and not greedy:
            self.torch.manual_seed(seed)          # per-prompt reproducible sampling
        messages = self._messages(record)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                return_tensors="pt", padding=True).to(self.device)
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=not greedy)
        if greedy:
            gen_kwargs["num_return_sequences"] = 1
        else:
            gen_kwargs.update(temperature=temperature, top_p=top_p, num_return_sequences=n)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        in_len = inputs["input_ids"].shape[1]
        gen = out[:, in_len:]
        return [self.processor.decode(g, skip_special_tokens=True) for g in gen]

    # Engine protocol
    def generate(self, records: Sequence[RecordLike], *, greedy: bool = True
                 ) -> list[GeneratedCompletion]:
        return [
            GeneratedCompletion(
                qa_id=record_get(r, "qa_id"),
                completion=self.generate_one(r, n=1, greedy=greedy)[0],
            )
            for r in records
        ]
