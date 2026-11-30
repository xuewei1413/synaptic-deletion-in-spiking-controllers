"""Analytic event schedules for the finite hand-specified motifs, not a simulator."""

from .full_plan import ROLES, events_for


def predictions(group, branch):
    events = events_for(group, branch)
    s, end = group.start, group.stop
    spikes = {role: [] for role in ROLES}

    def edge(time):
        if time is None or (group.boundary == "legacy" and time % 20 == 0):
            return None
        return time + 1

    def put(role, time):
        if time is not None and s <= time <= end:
            spikes[role].append(time)

    inputs = {role: [k for k, nodes in events.items() if ROLES[role] in nodes and k >= s]
              for role in ("A", "B", "P")}
    for role, times in inputs.items():
        spikes[role] = times[:]
    if group.motif == "T1":
        for time in inputs["A"]:
            for role in ("E1", "E2", "O1"):
                time = edge(time)
                put(role, time)
    elif group.motif == "T2":
        arrivals = [edge(t) for t in inputs["A"]]
        arrivals = sorted(t for t in arrivals if t is not None)
        # At most two excitatory arrivals: evaluate the closed form at each arrival.
        origin, residual = s - 1, -0.6 if group.history == "P" else 0.0
        unreset_arrivals = []
        for time in arrivals:
            voltage = residual * 0.8 ** (time - origin)
            voltage += sum(0.6 * 0.8 ** (time - a) for a in unreset_arrivals) + 0.6
            if voltage >= 0.4:
                put("X", time)
                put("O1", edge(time))
                origin, residual, unreset_arrivals = time, 0.0, []
            else:
                unreset_arrivals.append(time)
    elif group.motif in ("T3", "T3-S"):
        arrivals = []
        for source, intermediate in (("A", "E1"), ("B", "E2")):
            for time in inputs[source]:
                middle = edge(time)
                put(intermediate, middle)
                target = edge(middle)
                if group.motif == "T3-S":
                    put("X" if source == "A" else "Y", target)
                    put("O1" if source == "A" else "O0", edge(target))
                elif target is not None:
                    arrivals.append(target)
        for time in sorted(set(arrivals)):
            put("X", time)
            put("O1", edge(time))
    elif group.motif == "T4":
        e = edge(inputs["A"][0]) if inputs["A"] else None
        i = edge(inputs["B"][0]) if inputs["B"] else None
        put("E1", e)
        put("I", i)
        excitation, inhibition = edge(e), edge(i)
        if excitation is not None:
            voltage = 0.6
            if inhibition is not None and inhibition <= excitation:
                voltage -= 0.6 * 0.8 ** (excitation - inhibition)
            if voltage >= 0.4:
                put("X", excitation)
                put("O1", edge(excitation))
    elif group.motif == "T5" and inputs["A"]:
        first = edge(inputs["A"][0])
        if first is not None:
            if group.operation in ("cut_forward", "cut_return"):
                put("E1", first)
                put("O1", edge(first))
                if group.operation == "cut_return":
                    put("E2", edge(first))
            else:
                limit = end
                if group.boundary == "legacy":
                    limit = min(limit, ((first - 1) // 20 + 1) * 20)
                for time in range(first, limit + 1, 2):
                    put("E1", time)
                    following = edge(time)
                    put("E2", following)
                    if group.operation != "cut_output":
                        put("O1", following)
    values = []
    if group.motif == "T2" and group.history == "P" and branch in ("A", "F", "FS"):
        values.append({"field": "v_pre_threshold", "step": s + 1, "role": "X", "value": 0.216})
        if group.experiment == "E0.2" and branch == "FS" and group.gap == 1:
            values.append({"field": "v_pre_threshold", "step": s + 2, "role": "X", "value": 0.7728})
    if group.motif == "T3" and branch == "AB":
        values.append({"field": "v_pre_threshold", "step": s + 2, "role": "X", "value": 1.2})
    return {"spike_steps_global_in_analysis": {r: sorted(set(t)) for r, t in spikes.items()},
            "voltage_checks": values,
            "basis": "Finite path arrival, fixed threshold/reset, and explicit two-event decay formulas."}
