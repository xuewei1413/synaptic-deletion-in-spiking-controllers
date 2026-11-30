"""Conditional robustness scores and independent-block calibration; no model calls."""

import numpy as np
from scipy.stats import rankdata

NETWORKS = tuple(range(261300100,261300108))
FRACTIONS = (.01,.05,.1,.2)
BOOTSTRAP_SEED = 96111621


def clean(value):
    if isinstance(value, dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [clean(v) for v in value]
    if isinstance(value,np.ndarray):
        return clean(value.tolist())
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):
        return int(value)
    return value


def divide(a,b):
    a,b = np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)


def mean_finite(a,axis=None):
    a = np.asarray(a,float)
    ok = np.isfinite(a)
    return divide(np.where(ok,a,0).sum(axis=axis),ok.sum(axis=axis))


def validate(y,t,delivered):
    y,t,delivered = np.asarray(y),np.asarray(t),np.asarray(delivered)
    if y.ndim!=3 or y.shape[0]!=8 or y.shape[2]!=5 or y.shape[1]%8 or y.shape[1]<8 \
            or t.shape!=y.shape or delivered.shape!=y.shape or not np.isin(y,(0,1)).all() \
            or not np.isin(delivered,(False,True)).all() or not np.issubdtype(t.dtype,np.integer):
        raise ValueError("Complete fixed-panel paired score arrays required")
    if not delivered[:,:,0].all() or ((t[:,:,0]<1)|(t[:,:,0]>500)).any() \
            or ((y[:,:,0]==1)&(t[:,:,0]!=500)).any():
        raise ValueError("Invalid baseline outcome")
    for d in range(1,5):
        live=delivered[:,:,d].astype(bool)
        if ((t[:,:,d][live]<1)|(t[:,:,d][live]>480)).any() \
                or ((y[:,:,d]==1)&(t[:,:,d]!=480)).any() \
                or (live & (t[:,:,0]<=20)).any():
            raise ValueError("Invalid delivered suffix")
        if (t[:,:,d][~live]!=0).any() or (y[:,:,d][~live]!=0).any() or (t[:,:,0][~live]>20).any():
            raise ValueError("Non-delivered operation must alias pre-intervention failure")
    return y,t,delivered


def tensor(rows,block):
    y=np.full((8,64,5),-1,np.int8)
    t=np.zeros(y.shape,np.int16)
    delivered=np.zeros(y.shape,bool)
    for r in rows:
        i=NETWORKS.index(r["network_seed"])
        j,d=r["base_index"],r["dose_index"]
        if r["block"]!=block or type(j) is not int or not 0<=j<64 or type(d) is not int \
                or not 0<=d<=4 or y[i,j,d]!=-1 or type(r["failed"]) is not bool:
            raise ValueError("Mixed, duplicate or invalid RC1 row")
        steps=r["steps"]
        if type(steps) is not int:
            raise ValueError("Integer duration required")
        cap=500 if d==0 else 480
        value=bool(steps==cap and not r["failed"])
        if value!=r["completed"] or (r["delivered"] and not value and not r["failed"]):
            raise ValueError("Physical failure and completion disagree")
        y[i,j,d],t[i,j,d],delivered[i,j,d]=value,steps,r["delivered"]
    validate(y,t,delivered)
    return y,t,delivered


def arrays_profile(y,t):
    s0=y[:,:,0].astype(bool)
    su=y[:,:,1:].astype(bool)
    den=s0.sum(1)
    kept=(s0[:,:,None]&su).sum(1)
    events=np.stack((s0[:,:,None]&su,s0[:,:,None]&~su,~s0[:,:,None]&su,~s0[:,:,None]&~su),axis=-1).sum(1)
    loss=(np.maximum(t[:,:,0]-20,0)[:,:,None]-t[:,:,1:])/480.
    return dict(rho=divide(kept,den[:,None]),denominator=den,kept=kept,
        p0=s0.mean(1),pU=su.mean(1),events=events,
        conditional_loss=divide((loss*s0[:,:,None]).sum(1),den[:,None]),signed_loss=loss.mean(1))


def conservative(y,alpha=.05):
    n=y.shape[1]
    s0=y[:,:,0].astype(bool)
    b=s0.mean(1)[:,None]
    a=(s0[:,:,None]&y[:,:,1:].astype(bool)).mean(1)
    eps=float(np.sqrt(np.log(4/alpha)/(2*n)))
    low=divide(np.maximum(0,a-eps),np.minimum(1,b+eps))
    high=np.minimum(1,divide(np.minimum(1,a+eps),np.maximum(0,b-eps)))
    high=np.where(b-eps<=0,1.,high)
    return clean(dict(lower=low,upper=high,radius_for_joint_and_baseline=eps,n=n,
                      alpha=alpha,pointwise_not_simultaneous=True))


def summary(y,t,delivered):
    y,t,delivered=validate(y,t,delivered)
    p=arrays_profile(y,t)
    combined=mean_finite(p["rho"],axis=1)
    ranks=np.full(8,np.nan)
    good=np.isfinite(combined)
    if good.any():
        ranks[good]=rankdata(-combined[good],method="average")
    return clean(dict(network_seeds=NETWORKS,fractions=FRACTIONS,count_each=y.shape[1],
        **p,combined_rho=combined,combined_average_rank=ranks,
        macro_rho=mean_finite(p["rho"],axis=0),macro_conditional_loss=mean_finite(p["conditional_loss"],axis=0),
        event_order=["kept","new_failure","background_improved","background_still_failed"],
        delivered_counts=delivered.sum(1),not_delivered_counts=(~delivered).sum(1),
        conservative=conservative(y),no_truth_conditioning_in_forecast=True))


def sampled_bases(rng,n=64):
    return (np.arange(8)[:,None]+8*rng.integers(0,n//8,(8,n//8))).ravel()


def metrics(pred,actual):
    e=np.asarray(pred)-np.asarray(actual)
    valid=np.isfinite(e)
    c=mean_finite(pred,axis=1)-mean_finite(actual,axis=1)
    return dict(mae_by_dose=mean_finite(abs(e),axis=0),bias_by_dose=mean_finite(e,axis=0),
        valid_networks_by_dose=valid.sum(0),primary_20_mae=float(mean_finite(abs(e[:,3]))),
        primary_20_bias=float(mean_finite(e[:,3])),primary_20_max=float(np.max(abs(e[:,3][valid[:,3]]))) if valid[:,3].any() else np.nan,
        primary_20_signed_errors=e[:,3],combined_mae=float(mean_finite(abs(c))))


def quantiles(values):
    a=np.asarray(values,float)
    shape=a.shape[1:]
    flat=a.reshape((len(a),-1))
    out=np.full((flat.shape[1],2),np.nan)
    counts=np.isfinite(flat).sum(0)
    for j in range(flat.shape[1]):
        v=flat[:,j][np.isfinite(flat[:,j])]
        if len(v):
            out[j]=np.quantile(v,[.025,.975])
    return dict(interval_95=clean(out.reshape(shape+(2,))),defined_resamples=clean(counts.reshape(shape)),total_resamples=len(a))


def evaluation(ya,ta,da,yb,tb,db,actual_fractions,replicates=10000,seed=BOOTSTRAP_SEED):
    validate(ya,ta,da); validate(yb,tb,db)
    fa,fb=arrays_profile(ya,ta),arrays_profile(yb,tb)
    f=np.asarray(actual_fractions,float)
    if f.shape!=(8,4) or not np.isfinite(f).all() or not ((f>0)&(f<1)).all() or replicates<1:
        raise ValueError("Frozen actual dose matrix required")
    prefix=arrays_profile(ya[:,:16],ta[:,:16])["rho"]
    preds=dict(A64=fa["rho"],no_effect=np.ones((8,4)),dose_only=1-f,A16_prefix=prefix)
    point={k:metrics(v,fb["rho"]) for k,v in preds.items()}
    draws_a=np.empty((replicates,8,4)); draws_b=np.empty_like(draws_a)
    loss_a=np.empty_like(draws_a); loss_b=np.empty_like(draws_a)
    metric_draws={k:{s:[] for s in ("primary_20_mae","primary_20_bias","combined_mae","mae_by_dose")} for k in preds}
    comparison_samples={k:[] for k in preds if k!="A64"}
    rng=np.random.default_rng(seed)
    for r in range(replicates):
        ia,ib=sampled_bases(rng),sampled_bases(rng)
        a,b=arrays_profile(ya[:,ia],ta[:,ia]),arrays_profile(yb[:,ib],tb[:,ib])
        draws_a[r],draws_b[r]=a["rho"],b["rho"]
        loss_a[r],loss_b[r]=a["conditional_loss"],b["conditional_loss"]
        for name,pred in dict(A64=a["rho"],no_effect=preds["no_effect"],dose_only=preds["dose_only"],A16_prefix=prefix).items():
            m=metrics(pred,b["rho"])
            for key in metric_draws[name]:
                metric_draws[name][key].append(m[key])
        fixed_error=metrics(preds["A64"],b["rho"])["primary_20_mae"]
        for name in comparison_samples:
            comparison_samples[name].append(fixed_error-metrics(preds[name],b["rho"])["primary_20_mae"])
    comparisons={}
    for name in preds:
        point[name]["bootstrap"]={k:quantiles(v) for k,v in metric_draws[name].items()}
        if name!="A64":
            diff=np.asarray(comparison_samples[name])
            comparisons[name]=dict(primary_20_difference=point["A64"]["primary_20_mae"]-point[name]["primary_20_mae"],
                bootstrap=quantiles(diff),negative_means_A64_lower_error=True,
                frozen_A64_and_A16_scores=True,resampled_validation_B_only=True)
    return clean(dict(primary="20% HH deletion conditional robustness score MAE across fixed eight known mothers",
        metrics=point,paired_baseline_comparisons=comparisons,
        A_scores=summary(ya,ta,da),B_scores=summary(yb,tb,db),
        sampling=dict(seed=seed,replicates=replicates,independent_A_B=True,same_indices_for_networks_and_doses=True,
            mother_identities_resampled=False,condition_denominator_recomputed=True,
            A_rho=quantiles(draws_a),B_rho=quantiles(draws_b),
            A_conditional_loss=quantiles(loss_a),B_conditional_loss=quantiles(loss_b)),
        conditional_loss_mae_by_dose=mean_finite(abs(fa["conditional_loss"]-fb["conditional_loss"]),axis=0),
        p0_mae=float(abs(fa["p0"]-fb["p0"]).mean()),pU_mae_by_dose=abs(fa["pU"]-fb["pU"]).mean(0),
        B_has_episode_forecasts=False,not_static_structure_or_new_mother_theorem=True))
