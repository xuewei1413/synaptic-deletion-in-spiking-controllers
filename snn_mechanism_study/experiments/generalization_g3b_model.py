"""Known within-window voltage commands plus temporary matrices; frozen retention."""

import numpy as np
from .final_mechanism_model import ScheduledMemory,_native as old_native,_trace_fields
from .e6_long_memory.model import mask_select
from .e7_unseen_intervention.model import validate_weights


def probe(post,reference,fired,matrices,drive,commands,tick):
    h=min(16,19-tick)
    first=np.full(128,17,np.int8)
    margin=np.full(128,np.inf) if h else np.zeros(128)
    keep,drop,previous=post.copy(),reference.copy(),fired.astype(float)
    for delay in range(1,h+1):
        current=matrices[tick+delay]@previous if previous.any() else np.zeros(128)
        a,b=.8*keep,.8*drop
        a+=current;b+=current
        a[:8]+=drive;b[:8]+=drive
        a+=commands[tick+delay];b+=commands[tick+delay]
        sa,sb=a>=.4,b>=.4
        first[(first==17)&(sa!=sb)]=delay
        margin=np.minimum(margin,abs(a-.4))
        keep,drop,previous=np.where(sa,0.,a),np.where(sb,0.,b),sa.astype(float)
    return h,first,margin


def validate_commands(commands):
    q=np.asarray(commands,dtype=float)
    if q.shape!=(20,128) or not np.isfinite(q).all() or np.any(q[:,:8]) or np.any(q[:,126:]) or np.count_nonzero(q)>6:
        raise ValueError("At most six finite predeclared hidden voltage events required")
    return q


class JointMemory(ScheduledMemory):
    def forward(self,drive,matrices=None,commands=None):
        q=validate_commands(np.zeros((20,128)) if commands is None else commands)
        if not q.any():return super().forward(drive,matrices)
        drive=np.asarray(drive,float)
        if drive.shape!=(8,) or not np.isfinite(drive).all():raise ValueError("Current observation drive only")
        wt=np.repeat(self.wd[None],20,axis=0) if matrices is None else np.asarray(matrices,float)
        if wt.shape!=(20,128,128):raise ValueError("Known twenty-matrix schedule required")
        for w in wt:validate_weights(self.w0,w)
        previous,rp,rows=np.zeros(128),np.zeros(128),{}
        for tick in range(20):
            memory=self.memory_vector();oldmask=memory!=0
            incoming=np.zeros(128,bool)
            if self.guard is not None:incoming[self.guard[0]]=True
            current=wt[tick]@previous if previous.any() else np.zeros(128)
            edit=(wt[tick]-self.wd)@previous
            u,ur=.8*self.state(),.8*self.rv
            self.guard=None
            u+=current;ur+=self.w0@rp if rp.any() else np.zeros(128)
            u[:8]+=drive;ur[:8]+=drive
            u+=q[tick]
            fired,rfired=u>=.4,ur>=.4
            raw,self.rv=np.where(fired,0.,u),np.where(rfired,0.,ur)
            h,first,margin=probe(raw,self.rv,fired,wt,drive,q,tick)
            delta=raw-self.rv
            score=.8*abs(delta)*self.reach/(.4+margin)
            core=mask_select(delta,first,score,self.capacity)
            interface=np.r_[np.arange(8),[126,127]]
            core[interface]=delta[interface]!=0
            candidate=raw-np.where(core,raw,self.rv);candidate[:8]=0.;candidate[126:]=0.
            mscore=.8*abs(candidate)*self.reach/(.4+margin);mscore[oldmask]*=2.
            cache=mask_select(candidate,first,mscore,self.memory_capacity,excluded=core)
            self.mi,self.mv=np.flatnonzero(cache),candidate[cache].copy()
            self.indices,self.values=np.flatnonzero(core),raw[core].copy()
            if tick==19:self.protect(raw,fired,core,cache)
            saved=np.zeros(128,bool)
            if self.guard is not None:saved[self.guard[0]]=True
            values=dict(dense_v_pre=u,dense_v_post=raw,dense_spikes=fired,dense_synaptic=current,
                voltage_injection=q[tick],reference_pre=ur,reference_post=self.rv,reference_spikes=rfired,
                effective_v_post=self.state(),base_correction_mask=core,memory_mask=cache,
                memory_before=memory,memory_after=self.memory_vector(),probe_horizon=h,
                long_first_difference=first,long_min_margin=margin,priority_score=score,
                guard_saved_mask=saved,guard_active_mask=saved.copy(),guard_incoming_mask=incoming,edit_current=edit)
            for k,v in values.items():rows.setdefault(k,[]).append(np.array(v,copy=True))
            previous,rp=fired.astype(float),rfired.astype(float)
        self.window+=1
        trace={k:np.asarray(v) for k,v in rows.items()}
        counts=trace["dense_spikes"].sum(axis=0)
        return int(np.argmax(counts[-2:])),counts,_trace_fields(trace,trace["edit_current"])


def native(w,encoder,initial,obs,matrices=None,commands=None):
    q=validate_commands(np.zeros((20,128)) if commands is None else commands)
    if not q.any():return old_native(w,encoder,initial,obs,matrices)
    wt=np.repeat(w[None],20,axis=0) if matrices is None else np.asarray(matrices,float)
    if wt.shape!=(20,128,128):raise ValueError("Invalid matrix schedule")
    for matrix in wt:validate_weights(w,matrix)
    v,previous,rows=initial.copy(),np.zeros(128),{}
    drive=encoder.encode(obs)
    for tick in range(20):
        v*=.8
        current=wt[tick]@previous if previous.any() else np.zeros(128)
        v+=current;v[:8]+=drive*1.0/5.0;v+=q[tick]
        pre,fired=v.copy(),v>=.4
        v[fired]=0.
        values=dict(dense_v_pre=pre,dense_v_post=v,dense_spikes=fired,dense_synaptic=current,
            edit_current=(wt[tick]-w)@previous,voltage_injection=q[tick])
        for k,x in values.items():rows.setdefault(k,[]).append(np.array(x,copy=True))
        previous=fired.astype(float)
    trace={k:np.asarray(x) for k,x in rows.items()}
    counts=trace["dense_spikes"].sum(axis=0)
    return int(np.argmax(counts[-2:])),counts,v,trace
