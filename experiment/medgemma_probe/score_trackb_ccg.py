#!/usr/bin/env python3
"""CCG-AUC for a single verbalized-confidence Track-B system (DCPO / VL).

Reuses the EXACT decisive definition, compare() and source-image cluster bootstrap of the
published DualRead scorer (medgemma_probe/finalize_medgemma_hardneg_ccg.py), but for a system
that exposes one confidence field `c` (DCPO verbalized / VL harmonic) instead of DualRead's six
readout heads. Same hard-negative manifest, same grader, so the CCG-AUC is directly comparable
to the RLVR-token CCG column in the published MedGemma grounding table.
"""
from __future__ import annotations
import argparse, json, statistics
from pathlib import Path
import numpy as np

def read(p): return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]

def percentile(v):
    v=np.asarray(v,float)
    return {"lo":float(np.quantile(v,0.025)),"hi":float(np.quantile(v,0.975)),"mean":float(v.mean())}

def cluster_mean(values, clusters, n_boot, seed):
    values,clusters=np.asarray(values,float),np.asarray(clusters,object)
    uniq=list(dict.fromkeys(clusters.tolist()))
    grp={k:np.flatnonzero(clusters==k) for k in uniq}
    rng=np.random.default_rng(seed); est=np.empty(n_boot,float)
    for i in range(n_boot):
        ch=rng.integers(0,len(uniq),len(uniq))
        ri=np.concatenate([grp[uniq[j]] for j in ch]); est[i]=float(values[ri].mean())
    return {"point":float(values.mean()),"ci":percentile(est),"rows":int(len(values)),"clusters":len(uniq)}

def compare(real,hard): return (real>hard).astype(float)+0.5*(real==hard).astype(float)

def evaluate(real_path, hard_path, n_boot, seed, cfield="c"):
    real={str(r["qa_id"]):r for r in read(real_path)}
    hard={str(r["qa_id"]):r for r in read(hard_path)}
    keys=sorted(hard)
    rr,hh=[real[k] for k in keys],[hard[k] for k in keys]
    for l,r in zip(rr,hh):
        if l["question"]!=r["question"] or l["image_id"]==r["image_id"]:
            raise ValueError(f"invalid pair {l['qa_id']}")
        if l["gold"]==r["gold"]: raise ValueError(f"same gold {l['qa_id']}")
    rz=np.asarray([r["z"] for r in rr],int); hz=np.asarray([r["z"] for r in hh],int)
    source=np.asarray([r["image_id"] for r in rr],object)
    donor=np.asarray([r["image_id"] for r in hh],object)
    decisive=(rz==1)&(hz==0)
    if decisive.sum()==0: raise ValueError("decisive empty")
    rc=np.asarray([float(r[cfield]) for r in rr],float)
    hc=np.asarray([float(r[cfield]) for r in hh],float)
    vals=compare(rc[decisive],hc[decisive])
    return {
        "ccg":cluster_mean(vals,source[decisive],n_boot,seed+10),
        "mean_confidence_drop":cluster_mean(rc[decisive]-hc[decisive],source[decisive],n_boot,seed+20),
        "vrs":cluster_mean((rz-hz).astype(float),source,n_boot,seed),
        "decisive_rows":int(decisive.sum()),
        "decisive_source_images":len(set(source[decisive])),
        "decisive_donor_images":len(set(donor[decisive])),
        "accuracy_real":float(rz.mean()),"accuracy_hardneg":float(hz.mean()),
    }

def mean_std(xs): return {"mean":statistics.mean(xs),"std":statistics.pstdev(xs) if len(xs)>1 else 0.0,"seeds":xs}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)  # .../ccg/dcpo
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--n-boot",type=int,default=10000)
    ap.add_argument("--seed",type=int,default=20260720)
    ap.add_argument("--cfield",default="c")
    a=ap.parse_args()
    per={}
    for s in (43,17,29):
        per[str(s)]=evaluate(a.root/f"seed{s}/real/predictions.jsonl",
                             a.root/f"seed{s}/hardneg/predictions.jsonl",a.n_boot,a.seed,a.cfield)
    agg={"ccg_auc":mean_std([per[str(s)]["ccg"]["point"] for s in (43,17,29)]),
         "vrs":mean_std([per[str(s)]["vrs"]["point"] for s in (43,17,29)]),
         "confidence_drop":mean_std([per[str(s)]["mean_confidence_drop"]["point"] for s in (43,17,29)])}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({"schema":"trackb_ccg_3seed_v1","aggregate":agg,"per_seed":per},indent=2)+"\n")
    print(f"[trackb-ccg] wrote {a.out}")
    print(f"  CCG-AUC = {agg['ccg_auc']['mean']:.4f} +/- {agg['ccg_auc']['std']:.4f}   "
          f"(per-seed {[round(x,3) for x in agg['ccg_auc']['seeds']]})")
    print(f"  VRS     = {agg['vrs']['mean']:.4f} +/- {agg['vrs']['std']:.4f}")
    for s in (43,17,29):
        p=per[str(s)]; print(f"  seed{s}: decisive={p['decisive_rows']} rows, "
            f"src_img={p['decisive_source_images']} donor_img={p['decisive_donor_images']} "
            f"ccg={p['ccg']['point']:.3f} [{p['ccg']['ci']['lo']:.3f},{p['ccg']['ci']['hi']:.3f}]")

if __name__=="__main__": main()
