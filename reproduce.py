"""Portable replays from the released frozen networks and paired inputs."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from snn_mechanism_study.experiments.e1_m1.common import ObservationEncoder
from snn_mechanism_study.experiments.e2_m1.environment import clone
from snn_mechanism_study.experiments.e5e_automatic_protection_model import AutomaticMemory

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"snn_mechanism_study/results"
MODELS = ROOT/"replay_inputs"


def read(p):
    return json.loads(p.read_bytes())


def unique(root, pattern):
    p, = root.glob(pattern)
    return p


@lru_cache(None)
def encoder(cohort):
    d = read(MODELS/(cohort+"_encoder.json"))
    enc = ObservationEncoder(**{k:d[k] for k in ("mu","sigma","clip","input_gain")})
    assert enc.stats_hash()==d["stats_hash"]
    return enc


def run(w, snapshot, v, cohort, *, delete_after=None, prediction_reference=None):
    enc = encoder(cohort)
    env, obs = clone(snapshot)
    actions, counts, positions, spikes = [], [], [], []
    actor = None
    if prediction_reference is not None:
        actor = AutomaticMemory(prediction_reference, w, v, "automatic")
    try:
        while True:
            if delete_after is not None and env._elapsed_steps == 20:
                w = w.copy()
                w[tuple(delete_after.T)] = 0.
            if actor is None:
                a,c,v,tr = window(w, enc, v, obs, record=(not actions))
            else:
                a,c,tr = actor.forward(enc.encode(obs)/5.)
            if not actions and actor is None:
                spikes = tr["spikes"]
            actions.append(a)
            counts.append(c[-2:])
            obs,_,failed,end,_ = env.step(a)
            positions.append(env.unwrapped.state.copy())
            if failed or end:
                return np.array(actions), np.array(counts), np.array(positions), spikes, not failed
    finally:
        env.close()


def histories(holdout, forecast):
    d = unique(DATA,"M1_weight_state_cross_holdout_*" if holdout else "M1_weight_state_cross_20261119_v1")
    paths = sorted(d.glob("input_*.npz")) if holdout else [d/"input_261300107.npz"]
    tally = Counter()
    for p in paths:
        seed = p.stem.split("_")[-1]
        snap = read(p.with_suffix(".json"))
        with np.load(p) as z:
            for wi,h in product(range(2) if holdout else [1],range(2)):
                acts, first = [], []
                for delete in [0,1]:
                    w=z["weights"][wi].copy()
                    if delete:
                        w[tuple(z["edges"].T)] = 0.
                    a,c,pos,sp,_ = run(w,snap,z["voltages"][h],"weight_and_scoring",
                                        prediction_reference=z["weights"][0] if forecast else None)
                    with np.load(d/"truth"/f"n{seed}_w{wi}h{h}d{delete}.npz") as ref:
                        np.testing.assert_array_equal(a,ref["closed_actions"])
                        np.testing.assert_array_equal(c,ref["closed_counts"])
                        if not holdout:
                            np.testing.assert_array_equal(pos,ref["closed_environment"])
                            if not forecast:
                                np.testing.assert_array_equal(sp,np.unpackbits(ref["closed_spikes"][0],axis=-1,bitorder="little"))
                    first.append(sp)
                    acts.append(a)
                n=min(map(len,acts))
                dif=np.flatnonzero(acts[0][:n]!=acts[1][:n])
                tally[bool(len(dif))]+=1
                if not holdout:
                    assert dif[0]==h
                    if not forecast:
                        k,j=np.argwhere(first[0][:,8:126]!=first[1][:,8:126])[0]
                        assert (k,j+8)==(2,16)
                    print("107 history",h,"first divergent decision:",dif[0]+1,"episode end steps:",[20+len(a) for a in acts])
    if holdout:
        assert tally=={True:60,False:4}
    print("Action-divergent / nondivergent pairs:",tally[True],tally[False])


def scoring(tag, full):
    d=unique(DATA,f"*_{tag}_*")
    for sample in ("A","B") if full else ("B",):
        rows=read(d/f"{sample}_truth_rows.json")
        tested=0
        for row in rows:
            n,b=row["network_seed"],row["base_index"]
            if not full and (n!=261300103 or b!=0):
                continue
            with np.load(MODELS/f"{n}.npz") as f:
                w=f["weights"]
            state=read(unique(d,f"initial_states/{sample}/b{b:02d}/*/record.json"))
            edges=None
            if tag=="GF2":
                snap=state["distributions"][row["distribution"]]
            else:
                snap=state["snapshot"]
                if row["dose_index"]:
                    with np.load(unique(d,f"structures/{sample}/n{n}_b{b:02d}/*/curves.npz")) as edits:
                        edges=edits["selected_d"+str(row["dose_index"])]
            a,_,_,_,completed=run(w,snap,np.zeros(128),"weight_and_scoring",delete_after=edges)
            assert completed==row["completed"],row["id"]
            start=20 if edges is not None and row["delivered"] else 0
            assert len(a)==row["steps"]+start,row["id"]
            tested+=1
        print(tag,sample,"checked episode outcomes and termination steps:",tested)


def early(full):
    d=unique(DATA,"E2_M1_lesion_pilot*")
    total=Counter()
    nets=sorted((d/"snapshots").iterdir())
    for case in nets if full else nets[:1]:
        net=case.name.split("_")[0]
        snap=read(unique(case,"*/environment.json"))
        with np.load(unique(case,"*/initial_state.npz")) as f:
            v=f["v"]
        with np.load(MODELS/(net[1:]+".npz")) as f:
            w=f["weights"]
        ctrl,*_,ok=run(w,snap,v,"pathway_exploration")
        if not ok:
            continue
        for p in sorted(d.glob(f"variants/{net}_d*/*/structure.npz")):
            with np.load(p) as f:
                np.testing.assert_array_equal(w,f["original_weights"])
                a,*_,success=run(f["edited_weights"],snap,v,"pathway_exploration")
            total[not np.array_equal(a,ctrl),success]+=1
    if full:
        assert total=={(False,True):672,(True,True):509,(True,False):339},total
    print("(changed action sequence, success):",dict(total))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("analysis", choices=["history107","histories","early","scores"])
    parser.add_argument("--full",action="store_true",help="all early-deletion conditions or all score samples")
    parser.add_argument("--predict",action="store_true",help="use the original state-difference predictor in history tests")
    args=parser.parse_args()
    if args.analysis=="scores":
        for tag in ("GF2","RC1"):
            scoring(tag,args.full)
    elif args.analysis=="early":
        early(args.full)
    else:
        histories(args.analysis=="histories",args.predict)
