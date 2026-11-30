"""Warm-state G3-B rollout; fixed commands, own spikes and own closed-loop inputs."""

import os
for _name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"
import time
import numpy as np
from .e2_m1.environment import clone
from .generalization_g3_core import EXTRA_FLOAT,EXTRA_MASK,common
from .generalization_g3b_model import JointMemory,native


ROLES=("N","S","M","L","B","SB")


def schedules(w,spec,role):
    if role not in ROLES:raise ValueError("Unknown G3-B role")
    q=np.zeros((20,128));matrices=None
    if role in ("S","SB","M","L"):
        key="commands" if role in ("S","SB") else "matched_commands" if role=="M" else "late_commands"
        commands=spec[key]
        if commands is None:raise ValueError("Missing predeclared control")
        if not 0<len(commands)<=6:raise ValueError("Hidden event budget exceeded")
        for tick,node,delta in commands:
            if type(tick) is not int or type(node) is not int or not 0<=tick<20 or not 8<=node<126 or not np.isfinite(delta) or delta==0 or q[tick,node]!=0:
                raise ValueError("Invalid or duplicate command")
            q[tick,node]=delta
    if role in ("B","SB"):
        matrices=np.repeat(w[None],20,axis=0)
        for tick,output,node in spec["blocks"]:
            if type(tick) is not int or not 1<=tick<20 or output not in (126,127) or not 8<=node<126 or w[output,node]==0:
                raise ValueError("Invalid predeclared output path")
            matrices[tick,output,node]=0.
    return matrices,q


def metrics(data,mode,t):
    r=dict(steps=len(data["actions"]),start_elapsed_steps=t,end_elapsed_steps=t+len(data["actions"]))
    if mode=="closed_loop":
        failed=bool(data["terminated"][-1]);after=data["environment_state_after"]
        r.update(failed=failed,completed=bool(data["truncated"][-1] and not failed),
            cart_crossed=bool(abs(after[-1,0])>2.4),angle_crossed=bool(abs(after[-1,2])>12*np.pi/180),
            min_cart_margin=float(data["cart_margin"].min()),min_pole_margin=float(data["pole_margin"].min()))
    return r


def rollout(w,snapshot,initial,encoder,spec,role,mode,prediction,replay,heartbeat=None):
    if mode not in ("fixed_input","closed_loop"):raise ValueError("Invalid mode")
    t=snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    if not 0<=t<500 or snapshot["wrappers"][0]["fields"]["_max_episode_steps"]!=500:raise ValueError("Original clock required")
    if mode=="fixed_input" and (replay.dtype!=np.float32 or replay.shape[1:]!=(4,) or not 0<len(replay)<=20):raise ValueError("G2 known input prefix required")
    if initial.shape!=(128,) or not np.isfinite(initial).all():raise ValueError("Full real warm state required")
    started=time.perf_counter();matrices,q=schedules(w,spec,role)
    actor=JointMemory(w,w,initial) if prediction else None
    state,rows=initial.copy(),{}
    env,obs=clone(snapshot) if mode=="closed_loop" else (None,None)
    try:
        for wi in range(500-t if env is not None else len(replay)):
            observation=obs.copy() if env is not None else replay[wi].copy()
            drive=encoder.encode(observation);z=(observation.astype(float)-encoder.mu)/encoder.sigma
            before=actor.state() if actor else state.copy()
            at=wi==spec["anchor_window"]
            wt,commands=(matrices,q) if at else (None,None)
            if actor:
                action,counts,tr=actor.forward(drive/5.,wt,commands);final=actor.state()
            else:
                action,counts,state,tr=native(w,encoder,state,observation,wt,commands);final=state.copy()
            values=dict(observations=observation,encoded_drive=drive,preclip_z=z,clipped_coordinate_mask=abs(z)>encoder.clip,
                start_v=before,window_final_v=final,threshold_pre=tr["dense_v_pre"],
                spikes_packed=np.packbits(tr["dense_spikes"],axis=-1,bitorder="little"),counts=np.asarray(counts,np.uint8),
                actions=np.uint8(action),edit_current=tr["edit_current"],
                voltage_injection=tr.get("voltage_injection",np.zeros((20,128))),output_current=tr["dense_synaptic"][:,-2:])
            if prediction:
                for key in EXTRA_FLOAT:values[key]=tr[key]
                for key in EXTRA_MASK:values[key+"_packed"]=np.packbits(tr[key],axis=-1,bitorder="little")
            if env is not None:
                physical,clock=np.array(env.unwrapped.state,copy=True),env._elapsed_steps
                obs,reward,terminated,truncated,_=env.step(int(action));after=np.array(env.unwrapped.state,copy=True)
                values.update(environment_states=physical,environment_state_after=after,next_observations=obs.copy(),
                    elapsed_steps=np.int64(clock),rewards=np.float64(reward),terminated=np.bool_(terminated),truncated=np.bool_(truncated),
                    cart_margin=np.float64(1-abs(after[0])/2.4),pole_margin=np.float64(1-abs(after[2])/(12*np.pi/180)),
                    cart_outward_speed=np.float64(np.sign(after[0])*after[1]),pole_outward_speed=np.float64(np.sign(after[2])*after[3]))
            for key,value in values.items():rows.setdefault(key,[]).append(np.array(value,copy=True))
            if heartbeat and wi%25==0:heartbeat(wi+1)
            if env is not None and (terminated or truncated):break
    finally:
        if env is not None:env.close()
    data={k:np.asarray(v) for k,v in rows.items()};r=metrics(data,mode,t)
    r.update(seconds=time.perf_counter()-started,voltage_L1=float(abs(data["voltage_injection"]).sum()),
        realized_removed_current_L1=float(abs(data["edit_current"]).sum()),nominal_block_edge_ticks=len(spec["blocks"]) if role in ("B","SB") else 0,
        planned_voltage_L1=float(abs(q).sum()),reached_anchor=bool(spec["anchor_window"]<len(data["actions"])))
    return data,r
