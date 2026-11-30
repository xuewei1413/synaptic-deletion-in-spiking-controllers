"""G4 orchestration adapters; previously frozen dynamics are used unchanged."""

import os
for _name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"
from copy import deepcopy
import hashlib
import json
import numpy as np
from .generalization_g1_core import transformed_snapshot,SIGNS,run_branch
from .generalization_g2_core import checkpoint,initial_state,recipient,ROLES,LOCAL,natural_arrays


DISTRIBUTIONS=("D0","Dtheta","Domega","Dv","DC")
REFERENCE_FIELDS=("uncompressed_start_v","uncompressed_final_v")


def initial_snapshot(base,index,distribution):
    if distribution not in DISTRIBUTIONS:raise ValueError("Unregistered holdout distribution")
    if distribution!="DC":return transformed_snapshot(base,index,distribution)
    result=transformed_snapshot(base,index,"D0")
    raw=np.asarray(base["state"],float)
    value=np.asarray(result["state"],float)
    value[1:]=SIGNS[index%8]*(.06+.8*abs(raw[1:]))
    result["state"]=value.tolist();result["observation"]=value.astype(np.float32).tolist()
    return result


def natural_run(weights,snapshot,encoder,prediction,heartbeat=None):
    data,metrics=run_branch(weights,snapshot,encoder,prediction,heartbeat)
    # run_branch asserts raw/reference/effective equality at every natural tick.
    data["uncompressed_start_v"]=data["start_v"].copy()
    data["uncompressed_final_v"]=data["window_final_v"].copy()
    metrics.update(full_uncompressed_reference_verified=bool(prediction),natural_no_edits=True)
    return data,metrics


def base_arrays(data):
    return {k:v for k,v in data.items() if k not in REFERENCE_FIELDS}


def suffix(data,offset,mode):
    return natural_arrays(base_arrays(data),offset,mode)


def history_context(base0,basec,forecast0,forecastc,t=20):
    lengths=[len(forecast0["actions"]),len(forecastc["actions"])]
    if any(t>=n for n in lengths):return dict(available=False,reason="missing_live_donor_no_replacement",lengths=lengths),None
    for a in (forecast0,forecastc):
        np.testing.assert_array_equal(a["uncompressed_start_v"],a["start_v"])
        np.testing.assert_array_equal(a["uncompressed_final_v"],a["window_final_v"])
    meta=dict(available=True,completed_steps=t,snapshots={"E0":checkpoint(base0,forecast0,t),"ED":checkpoint(basec,forecastc,t)},
        donor_source="Full uncompressed natural-reference forecasts, sealed before truth")
    raw=dict(v0=forecast0["uncompressed_start_v"][t].copy(),vd=forecastc["uncompressed_start_v"][t].copy(),
        fixed_E0=forecast0["observations"][t:t+20].copy(),fixed_ED=forecastc["observations"][t:t+20].copy())
    return meta,raw


def history_identity(snapshot,voltage,mode,observations):
    h=hashlib.sha256(json.dumps(dict(snapshot=snapshot,mode=mode),sort_keys=True,separators=(",",":")).encode())
    for a in (np.asarray(voltage),np.asarray(observations) if mode=="fixed_input" else np.empty(0)):
        h.update(a.dtype.str.encode());h.update(a.tobytes())
    return h.hexdigest()


def donor_equal(forecast,truth,t=20):
    if t>=min(len(forecast["actions"]),len(truth["actions"])):raise ValueError("Donor checkpoint absent")
    for key in ("start_v","window_final_v","threshold_pre","spikes_packed","counts","actions",
                "observations","environment_states","environment_state_after","elapsed_steps","terminated","truncated"):
        a,b=forecast[key][:t+1],truth[key][:t+1]
        if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():raise ValueError("Donor is not bitwise reproducible: "+key)
    for a,b in ((forecast["uncompressed_start_v"],forecast["start_v"]),
                (forecast["uncompressed_final_v"],forecast["window_final_v"]),
                (forecast["uncompressed_start_v"][t],truth["start_v"][t])):
        if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():raise ValueError("Compressed or changed donor state")
    return True
