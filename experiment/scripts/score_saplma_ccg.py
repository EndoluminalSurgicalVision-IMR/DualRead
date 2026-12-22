#!/usr/bin/env python3
"""Natural and strict-same-answer CCG-AUC for SAPLMA on both backbones.

Refits the probe exactly as fit_saplma_probe.py does (same deterministic seed,
same image-disjoint partition, same selection rule and temperature), then scores
it on the real and hard-negative conditions of the frozen CCG manifest.  The
decisive set and the bootstrap are the published ones, so the row is directly
comparable with every other CCG number in the paper.
"""
from __future__ import annotations
import argparse
import json, statistics as st, sys
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP.parent))
from scripts.fit_saplma_probe import ROOT, SEEDS, load  # noqa: E402
from medgemma_probe.finalize_medgemma_hardneg_ccg import BASE_SEED, cluster_mean, compare  # noqa: E402
from src.data.correct_v2 import canonicalize  # noqa: E402

CCG_REAL = {
    'medgemma': lambda s: EXP/f'medgemma_probe/grounding_hardneg/medgemma_exact2gpu_3seed_v1/seed{s}/real_predictions.jsonl',
    'qwen':     lambda s: EXP/f'artifacts/natural_visual_verifier/qwen_hardneg_ccg_fourgpu_3seed_v1/seed{s}_real.jsonl',
}
CCG_HARD = {
    'medgemma': lambda s: EXP/f'medgemma_probe/grounding_hardneg/medgemma_exact2gpu_3seed_v1/seed{s}/hardneg_predictions.jsonl',
    'qwen':     lambda s: EXP/f'artifacts/natural_visual_verifier/qwen_hardneg_ccg_fourgpu_3seed_v1/seed{s}_hardneg.jsonl',
}

def rows(p): return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]

def probe_scores(backbone, seed, device):
    """Refit and return calibrated SAPLMA confidence for real and hardneg states."""
    import torch
    from torch import nn
    from scripts.fit_saplma_probe import LAYERS, FIT_SEED
    from dualread.reader import is_calibration_image
    from src.evaluation import metrics as M
    from scipy.optimize import minimize_scalar

    th, tz, trows = load(backbone, seed, 'train')
    flags = np.asarray([is_calibration_image(str(r['image_id'])) for r in trows])
    fi, ci = np.flatnonzero(~flags), np.flatnonzero(flags)
    torch.manual_seed(FIT_SEED); np.random.seed(FIT_SEED)
    mean = th[fi].mean(0); scale = th[fi].std(0); scale[scale < 1e-6] = 1.0
    std = lambda x: torch.as_tensor((x-mean)/scale, dtype=torch.float32, device=device)
    dims = [th.shape[1], *LAYERS]; blocks = []
    for a, b in zip(dims[:-1], dims[1:]): blocks += [nn.Linear(a, b), nn.ReLU()]
    blocks.append(nn.Linear(dims[-1], 1))
    model = nn.Sequential(*blocks).to(device)
    xf, xc = std(th[fi]), std(th[ci])
    yf = torch.as_tensor(tz[fi], dtype=torch.float32, device=device); zc = tz[ci]
    pw = torch.as_tensor([float((yf==0).sum())/max(float((yf==1).sum()),1.)], device=device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=2e-6)
    best, bs, pat = -1e18, None, 0
    for _ in range(200):
        model.train(); order = torch.randperm(len(fi), device=device)
        for s0 in range(0, len(fi), 32):
            idx = order[s0:s0+32]; opt.zero_grad(set_to_none=True)
            torch.nn.functional.binary_cross_entropy_with_logits(
                model(xf[idx]).squeeze(-1), yf[idx], pos_weight=pw).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.inference_mode(): p = torch.sigmoid(model(xc).squeeze(-1)).float().cpu().numpy()
        sc = 0.6*M.auroc(p, zc) + 0.4*(1-float(M.ece_10(p, zc)))
        if sc > best: best, bs, pat = sc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            pat += 1
            if pat >= 20: break
    model.load_state_dict(bs); model.eval()
    with torch.inference_mode(): cl = model(xc).squeeze(-1).float().cpu().numpy().astype(np.float64)
    tgt = zc.astype(np.float64)
    obj = lambda lt: float(np.mean(np.maximum(cl/np.exp(lt),0)-cl/np.exp(lt)*tgt+np.log1p(np.exp(-np.abs(cl/np.exp(lt))))))
    T = float(np.exp(minimize_scalar(obj, bounds=(-4,4), method='bounded').x))
    out = {}
    for split, tag in (('slake_test','real'), ('hardneg','hardneg')):
        h, _, meta = load(backbone, seed, split)
        with torch.inference_mode():
            lg = model(std(h)).squeeze(-1).float().cpu().numpy().astype(np.float64)
        out[tag] = dict(zip([m['qa_id'] for m in meta],
                            1/(1+np.exp(-np.clip(lg/T, -40, 40)))))
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", nargs="?", default="cuda", help="PyTorch device, e.g. cpu or cuda")
    device = parser.parse_args().device
    result = {}
    predictions_root = ROOT / "ccg_predictions"
    predictions_root.mkdir(parents=True, exist_ok=True)
    for backbone in ('qwen', 'medgemma'):
        per = {}
        for seed in SEEDS:
            sc = probe_scores(backbone, seed, device)
            real = {str(r['qa_id']): r for r in rows(CCG_REAL[backbone](seed))}
            hard = {str(r['qa_id']): r for r in rows(CCG_HARD[backbone](seed))}
            keys = sorted(hard)
            rz = np.asarray([real[k]['z'] for k in keys], int)
            hz = np.asarray([hard[k]['z'] for k in keys], int)
            src = np.asarray([real[k]['image_id'] for k in keys], object)
            dec = (rz == 1) & (hz == 0)
            rc = np.asarray([sc['real'][k] for k in keys], float)
            hc = np.asarray([sc['hardneg'][k] for k in keys], float)
            rcanon = np.asarray([
                canonicalize(real[k].get('parsed_answer'), real[k].get('answer_type'))
                for k in keys
            ], object)
            hcanon = np.asarray([
                canonicalize(hard[k].get('parsed_answer'), hard[k].get('answer_type'))
                for k in keys
            ], object)
            strict = dec & (rcanon != '') & (rcanon == hcanon)
            per[str(seed)] = {
                'natural_decisive': cluster_mean(
                    compare(rc[dec], hc[dec]), src[dec], 10000, BASE_SEED + 900 + seed
                ),
                'same_canonical_answer_decisive': cluster_mean(
                    compare(rc[strict], hc[strict]), src[strict], 10000, BASE_SEED + 1900 + seed
                ),
                'decisive_rows': int(dec.sum()),
                'same_canonical_answer_rows': int(strict.sum()),
            }
            for condition, source_rows, scores in (
                ('real', real, sc['real']),
                ('hardneg', hard, sc['hardneg']),
            ):
                target = predictions_root / f'{backbone}_seed{seed}_{condition}.jsonl'
                with target.open('w', encoding='utf-8') as handle:
                    for key in keys:
                        handle.write(json.dumps({
                            'qa_id': key,
                            'saplma': float(scores[key]),
                            'z': int(source_rows[key]['z']),
                        }, sort_keys=True) + '\n')
            print(
                f'{backbone} seed{seed}: decisive={int(dec.sum())} '
                f'natural={per[str(seed)]["natural_decisive"]["point"]:.4f} '
                f'same-answer rows={int(strict.sum())} '
                f'strict={per[str(seed)]["same_canonical_answer_decisive"]["point"]:.4f}',
                flush=True,
            )
        natural = [per[str(s)]['natural_decisive']['point'] for s in SEEDS]
        strict = [per[str(s)]['same_canonical_answer_decisive']['point'] for s in SEEDS]
        result[backbone] = {
            'natural_decisive': {
                'mean': st.mean(natural),
                'std_sample': st.stdev(natural),
                'seeds_lower_ci_above_half': sum(
                    per[str(s)]['natural_decisive']['ci']['lo'] > 0.5 for s in SEEDS
                ),
            },
            'same_canonical_answer_decisive': {
                'mean': st.mean(strict),
                'std_sample': st.stdev(strict),
                'seeds_lower_ci_above_half': sum(
                    per[str(s)]['same_canonical_answer_decisive']['ci']['lo'] > 0.5
                    for s in SEEDS
                ),
            },
            'per_seed': per,
        }
        # Backward-compatible top-level fields used by the original table scripts.
        result[backbone]['mean'] = result[backbone]['natural_decisive']['mean']
        result[backbone]['std_sample'] = result[backbone]['natural_decisive']['std_sample']
        result[backbone]['seeds_lower_ci_above_half'] = (
            result[backbone]['natural_decisive']['seeds_lower_ci_above_half']
        )
        print(
            f'== {backbone}: natural {st.mean(natural):.3f}±{st.stdev(natural):.3f}; '
            f'strict {st.mean(strict):.3f}±{st.stdev(strict):.3f}'
        )
    (ROOT/'ccg_result.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')

if __name__ == '__main__':
    main()
