"""RC1 adapters around frozen M1 kernels; no new neuron or readout rules."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import time
import numpy as np
from .e1_m1.dynamics import window
from .e2_m1.environment import clone
from .e5e_automatic_protection_model import AutomaticMemory, select_reset
from .e6_long_memory.model import mask_select
from .e6_state_restoration.storage import distances
from .generalization_g4_core import natural_run
from .generalization_g2_core import checkpoint
from .generalization_g3_review import BASE, ENV, unpack
from .generalization_g1_review import env_after

COMMON = BASE + ENV


def common(data, start=0):
    return {k: data[k][start:].copy() for k in COMMON}


def branchpoint(snapshot, baseline):
    if len(baseline["actions"]) <= 20 or baseline["terminated"][:20].any():
        return None
    return checkpoint(snapshot, baseline, 20), baseline["start_v"][20].copy()


def baseline_run(w, snapshot, encoder, prediction, beat=None):
    data, metrics = natural_run(w, snapshot, encoder, prediction, beat)
    return common(data), dict(metrics, start_elapsed_steps=0, end_elapsed_steps=len(data["actions"]))


def rollout(w0, wd, snapshot, initial, encoder, prediction, beat=None):
    started = time.perf_counter()
    actor = AutomaticMemory(w0, wd, initial, "automatic") if prediction else None
    voltage, rows = np.asarray(initial, float).copy(), {}
    env, observation = clone(snapshot)
    start = env._elapsed_steps
    edited = bool(np.any(w0 != wd))
    try:
        for wi in range(500-start):
            before = np.asarray(env.unwrapped.state, float).copy()
            obs, clock = observation.copy(), env._elapsed_steps
            drive = encoder.encode(obs)
            z = (obs.astype(float)-encoder.mu)/encoder.sigma
            sv = actor.state() if actor else voltage.copy()
            if actor:
                action, counts, tr = actor.forward(drive/5.)
                pre, fired, final = tr["dense_v_pre"], tr["dense_spikes"], actor.state()
            else:
                action, counts, voltage, tr = window(wd, encoder, voltage, obs, record=True)
                pre, fired, final = tr["v_pre"], tr["spikes"], voltage.copy()
            observation, reward, terminated, truncated, _ = env.step(int(action))
            after = np.asarray(env.unwrapped.state, float).copy()
            values = dict(observations=obs, encoded_drive=drive, preclip_z=z,
                clipped_coordinate_mask=np.abs(z)>encoder.clip, start_v=sv, window_final_v=final,
                threshold_pre=np.asarray(pre, np.float64),
                spikes_packed=np.packbits(fired.astype(np.uint8), axis=-1, bitorder="little"),
                counts=np.asarray(counts, np.uint8), actions=np.uint8(action),
                environment_states=before, environment_state_after=after,
                next_observations=observation.copy(), elapsed_steps=np.int64(clock),
                rewards=np.float64(reward), terminated=np.bool_(terminated), truncated=np.bool_(truncated),
                cart_margin=np.float64(1.-abs(after[0])/2.4),
                pole_margin=np.float64(1.-abs(after[2])/(12*np.pi/180)),
                cart_outward_speed=np.float64(np.sign(after[0])*after[1]),
                pole_outward_speed=np.float64(np.sign(after[2])*after[3]))
            if actor and edited:
                values.update(rc_reference_pre=tr["reference_pre"], rc_first=tr["long_first_difference"],
                              rc_margin=tr["long_min_margin"])
                for short, name in (("core", "base_correction_mask"), ("memory", "memory_mask"), ("guard", "guard_saved_mask")):
                    values["rc_"+short+"_packed"] = np.packbits(tr[name].astype(np.uint8), axis=-1, bitorder="little")
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if beat and wi % 25 == 0:
                beat(wi+1)
            if terminated or truncated:
                break
    finally:
        env.close()
    data = {k: np.asarray(v) for k, v in rows.items()}
    n = len(data["actions"])
    failed = bool(data["terminated"][-1])
    metrics = dict(steps=n, failed=failed, completed=bool(start+n == 500 and not failed),
        start_elapsed_steps=start, end_elapsed_steps=start+n, seconds=time.perf_counter()-started,
        original_reference_is_computed=bool(prediction), no_physical_correction=True,
        prediction_variant="automatic" if prediction else "native")
    return data, metrics


def audit(data, w0, wd, initial, enc, snapshot, prediction):
    pre, s = data["threshold_pre"], unpack(data["spikes_packed"])
    n, start = len(data["actions"]), snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    assert 0 < n <= 500-start and pre.shape == (n,20,128) and np.isfinite(pre).all()
    np.testing.assert_array_equal(s, pre >= .4)
    post = np.where(s, 0., pre)
    ref_residual, guards = 0., 0
    effective = post
    if "rc_reference_pre" in data:
        assert prediction
        rp = np.where(data["rc_reference_pre"] >= .4, 0., data["rc_reference_pre"])
        rs = data["rc_reference_pre"] >= .4
        core, cache, guard = (unpack(data["rc_"+k+"_packed"]) for k in ("core","memory","guard"))
        assert not (core & cache).any() and (core[:,:,8:126].sum(2) <= 20).all()
        assert (cache.sum(2) <= 16).all() and not cache[:,:,:8].any() and not cache[:,:,126:].any()
        assert not guard[:,:19].any() and (guard.sum(2) <= 1).all() and not (guard & (core|cache)).any()
        candidate = post-np.where(core, post, rp)
        candidate[:,:,:8], candidate[:,:,126:] = 0., 0.
        memory = np.where(cache, candidate, 0.)
        effective = np.where(core, post, rp)+memory
        effective = np.where(guard, post, effective)
        reach = np.asarray([1./(d+1) if d<129 else 0. for d in distances(wd)])
        oldmask = np.zeros(128, bool)
        for wi in range(n):
            for tick in range(20):
                first, margin = data["rc_first"][wi,tick], data["rc_margin"][wi,tick]
                assert np.isin(first, np.arange(1,18)).all() and (margin >= 0).all()
                delta = post[wi,tick]-rp[wi,tick]
                score = .8*abs(delta)*reach/(.4+margin)
                ec = mask_select(delta, first, score, 20)
                ec[np.r_[0:8,126:128]] = delta[np.r_[0:8,126:128]] != 0.
                np.testing.assert_array_equal(ec, core[wi,tick])
                mscore = .8*abs(candidate[wi,tick])*reach/(.4+margin)
                mscore[oldmask] *= 2.
                em = mask_select(candidate[wi,tick], first, mscore, 16, excluded=ec)
                np.testing.assert_array_equal(em, cache[wi,tick])
                node = select_reset(post[wi,tick], rp[wi,tick], s[wi,tick], ec, em, reach) if tick == 19 else None
                eg = np.zeros(128, bool)
                if node is not None:
                    eg[node] = True
                np.testing.assert_array_equal(eg, guard[wi,tick])
                oldmask = memory[wi,tick] != 0.
        rv0 = np.concatenate((np.asarray(initial)[None,:], rp[:-1,-1]), axis=0)
        prev_rv = np.concatenate((rv0[:,None,:], rp[:,:-1]), axis=1)
        prev_rs = np.concatenate((np.zeros((n,1,128)), rs[:,:-1].astype(float)), axis=1)
        ur = .8*prev_rv
        ur += prev_rs @ w0.T
        ur[:,:,:8] += data["encoded_drive"][:,None,:]/5.
        ref_residual = float(abs(ur-data["rc_reference_pre"]).max())
        assert ref_residual <= 1e-12
        guards = int(guard.sum())
    np.testing.assert_array_equal(data["start_v"][0], initial)
    np.testing.assert_array_equal(data["window_final_v"], effective[:,-1])
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    prev_v = np.concatenate((data["start_v"][:,None,:], effective[:,:-1]), axis=1)
    prev_s = np.concatenate((np.zeros((n,1,128)), s[:,:-1].astype(float)), axis=1)
    u = .8*prev_v
    u += prev_s @ wd.T
    u[:,:,:8] += data["encoded_drive"][:,None,:]/5.
    nr = float(abs(u-pre).max())
    assert nr <= 1e-12
    np.testing.assert_array_equal(data["counts"], s.sum(1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:,-2:], axis=1))
    obs = data["observations"]
    z = (obs.astype(float)-np.array(enc["mu"]))/np.array(enc["sigma"])
    clipped = np.clip(z,-enc["clip"],enc["clip"])
    drive = np.empty((n,8))
    drive[:,::2],drive[:,1::2] = enc["input_gain"]*np.maximum(clipped,0),enc["input_gain"]*np.maximum(-clipped,0)
    np.testing.assert_array_equal(drive, data["encoded_drive"])
    np.testing.assert_array_equal(z, data["preclip_z"])
    np.testing.assert_array_equal(abs(z)>enc["clip"],data["clipped_coordinate_mask"])
    np.testing.assert_array_equal(data["environment_states"][0], snapshot["state"])
    np.testing.assert_array_equal(obs,data["environment_states"].astype(np.float32))
    np.testing.assert_array_equal(data["next_observations"],data["environment_state_after"].astype(np.float32))
    np.testing.assert_array_equal(data["environment_states"][1:],data["environment_state_after"][:-1])
    er = float(abs(env_after(data["environment_states"],data["actions"])-data["environment_state_after"]).max())
    assert er <= 1e-12
    after = data["environment_state_after"]
    physical = (abs(after[:,0])>2.4)|(abs(after[:,2])>12*np.pi/180)
    np.testing.assert_array_equal(physical,data["terminated"])
    np.testing.assert_array_equal(data["elapsed_steps"],np.arange(start,start+n))
    np.testing.assert_array_equal(data["truncated"],np.arange(start+1,start+n+1)>=500)
    np.testing.assert_array_equal(data["rewards"],np.ones(n))
    assert not physical[:-1].any() and not data["truncated"][:-1].any()
    assert physical[-1] or data["truncated"][-1]
    return dict(neural_residual=nr, reference_residual=ref_residual, environment_residual=er,
                steps=n, failed=bool(physical[-1]), completed=bool(start+n==500 and not physical[-1]), guards=guards)
