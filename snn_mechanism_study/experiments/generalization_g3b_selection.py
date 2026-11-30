"""Bounded recorded-event selection; no model, environment, or outcome search."""

from itertools import combinations
import numpy as np


def spikes(data):
    return np.unpackbits(data["spikes_packed"],axis=-1,count=128,bitorder="little").astype(bool)


def select(a,b,w,types):
    n=min(len(a["actions"]),len(b["actions"]))
    differences=np.flatnonzero(a["actions"][:n]!=b["actions"][:n])
    if not len(differences): return dict(eligible=False,reason="no_recorded_action_difference")
    wi=int(differences[0])
    np.testing.assert_array_equal(a["observations"][:wi+1],b["observations"][:wi+1])
    sa,sb=spikes(a),spikes(b)
    ca,cb=a["counts"][wi,-2:].astype(int),b["counts"][wi,-2:].astype(int)
    events=[];tested=0
    for tick,column in np.argwhere(sa[wi,:,-2:]!=sb[wi,:,-2:]):
        tick,o=int(tick),int(column+126)
        if tick==0: continue
        pool=(np.flatnonzero((sa[wi,tick-1,8:126]!=sb[wi,tick-1,8:126])&(w[o,8:126]!=0))+8).tolist()
        eligible=[]
        for size in range(1,min(3,len(pool))+1):
            for js in combinations(pool,size):
                tested+=1
                delta=sum(float(w[o,j])*(int(sa[wi,tick-1,j])-int(sb[wi,tick-1,j])) for j in js)
                u=float(b["threshold_pre"][wi,tick,o])+delta
                if (u>=.4)!=bool(sa[wi,tick,o]) or abs(u-.4)<=1e-12: continue
                q=[float(a["threshold_pre"][wi,tick-1,j]-b["threshold_pre"][wi,tick-1,j]) for j in js]
                eligible.append(dict(tick=tick,output=o,parents=list(js),q=q,
                    corrected_output_pre=u,natural_fired=bool(sa[wi,tick,o]),hybrid_fired=bool(sb[wi,tick,o]),
                    natural_parent_pre=[float(a["threshold_pre"][wi,tick-1,j]) for j in js],
                    natural_parent_fired=[bool(sa[wi,tick-1,j]) for j in js],
                    priority=[size,sum(abs(x) for x in q),tick,o,list(js)]))
            if eligible: break
        if eligible: events.append(min(eligible,key=lambda e:tuple(e["priority"][:-1])+tuple(e["parents"])))
    plans=[]
    for size in (1,2):
        for chosen in combinations(events,size):
            cc=cb.copy();commands={};valid=True
            for event in chosen:
                cc[event["output"]-126]+=int(event["natural_fired"])-int(event["hybrid_fired"])
                for j,q in zip(event["parents"],event["q"]):
                    key=(event["tick"]-1,j)
                    if key in commands and commands[key]!=q: valid=False
                    commands[key]=q
            if not valid or int(np.argmax(cc))!=int(a["actions"][wi]): continue
            cmd=[[t,j,q] for (t,j),q in sorted(commands.items())]
            key=(len(cmd),sum(abs(v[2]) for v in cmd),tuple((e["tick"],e["output"],tuple(e["parents"])) for e in chosen))
            plans.append((key,dict(anchor_window=wi,commands=cmd,output_events=list(chosen),
                blocks=sorted({(e["tick"],e["output"],j) for e in chosen for j in e["parents"]}),
                static_corrected_counts=cc.tolist())))
    if not plans: return dict(eligible=False,reason="no_static_plan_within_3_parents_2_events",first_action_window=wi,
                              tested_parent_combinations=tested)
    key,spec=min(plans,key=lambda x:x[0])
    assert len(spec["commands"])<=6
    targets=sorted({c[1] for c in spec["commands"]})
    indegree,outdegree=(w!=0).sum(axis=1),(w!=0).sum(axis=0)
    mapping={};matches=[]
    for j in targets:
        requirements=sorted({e["output"] for e in spec["output_events"] if j in e["parents"]})
        ticks=[c[0] for c in spec["commands"] if c[1]==j]
        pool=[]
        for k in range(8,126):
            if k in targets or k in mapping.values() or types[k]!=types[j] or any(w[o,k]!=w[o,j] for o in requirements):continue
            gap=sum(abs(abs(float(b["threshold_pre"][wi,t,k])-.4)-abs(float(b["threshold_pre"][wi,t,j])-.4)) for t in ticks)
            degree=abs(int(indegree[k])-int(indegree[j]))+abs(int(outdegree[k])-int(outdegree[j]))
            pool.append((gap,degree,k))
        if not pool:
            matches.append(dict(source_target=j,available=False));break
        pick=min(pool);mapping[j]=pick[2]
        matches.append(dict(source_target=j,available=True,matched_target=pick[2],priority=list(pick),candidates=len(pool)))
    spec["matched_commands"]=[[t,mapping[j],q] for t,j,q in spec["commands"]] if len(mapping)==len(targets) else None
    lo,hi=min(c[0] for c in spec["commands"]),max(c[0] for c in spec["commands"])
    shift=3 if hi<=16 else -3 if lo>=3 else None
    spec["late_commands"]=[[t+shift,j,q] for t,j,q in spec["commands"]] if shift is not None else None
    spec["late_shift"]=shift
    spec["blocks"]=[list(x) for x in spec["blocks"]]
    return dict(eligible=True,reason="selected_static_plan_not_a_rollout",spec=spec,matching=matches,
        natural_counts=ca.tolist(),hybrid_counts=cb.tolist(),natural_action=int(a["actions"][wi]),
        hybrid_action=int(b["actions"][wi]),tested_parent_combinations=tested,eligible_output_events=len(events),
        complete_plan_candidates=len(plans),selection_reads_new_truth=False,selection_model_forward_calls=0)
