"""Frozen score definitions and fixed-panel, independent-block uncertainty."""

import numpy as np
from scipy.stats import rankdata


NETWORKS = tuple(range(261300100, 261300108))
DISTRIBUTIONS = ("D0", "Dtheta", "Domega", "Dv", "DC")
BOOTSTRAP_SEED = 96111321


def outcome(steps, failed):
    if type(steps) is not int or not 1 <= steps <= 500 or type(failed) is not bool:
        raise ValueError("Invalid physical completion record")
    if steps < 500 and not failed:
        raise ValueError("A sub-horizon native episode must have failed")
    return int(steps == 500 and not failed)


def tensor(rows, block):
    y = np.full((8, 64, 5), -1, np.int8)
    lengths = np.zeros_like(y, dtype=np.int16)
    for r in rows:
        if r["block"] != block:
            raise ValueError("Mixed sample blocks in a score")
        i = NETWORKS.index(r["network_seed"])
        j = r["base_index"]
        k = DISTRIBUTIONS.index(r["distribution"])
        if type(j) is not int or not 0 <= j < 64 or y[i, j, k] != -1:
            raise ValueError("Duplicate or invalid GF2 sample")
        value = outcome(r["steps"], r["failed"])
        if bool(value) != r["completed"]:
            raise ValueError("Completion flag disagrees with physical failure")
        y[i, j, k] = value
        lengths[i, j, k] = r["steps"]
    if (y < 0).any():
        raise ValueError("GF2 score requires all 2560 registered samples")
    return y, lengths


def correlation(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (8,) or b.shape != (8,) or not np.isfinite([a, b]).all():
        raise ValueError("Eight finite fixed-panel scores required")
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a, method="average"), rankdata(b, method="average"))[0, 1])


def profiles(probabilities):
    p = np.asarray(probabilities, float)
    if p.shape != (8, 5) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid GF2 score matrix")
    result = []
    combined = p[:, 1:].mean(axis=1)
    dc_ranks = rankdata(-p[:, 4], method="average")
    combined_ranks = rankdata(-combined, method="average")
    for i, seed in enumerate(NETWORKS):
        result.append(dict(network_seed=seed, per_distribution=p[i].tolist(),
            shifted_combined=float(combined[i]), worst_shift=float(p[i, 1:].min()),
            DC_minus_D0=float(p[i, 4]-p[i, 0]),
            distribution_minus_D0=(p[i]-p[i, 0]).tolist(),
            DC_average_rank=float(dc_ranks[i]), combined_average_rank=float(combined_ranks[i])))
    return result


def score_summary(y, lengths=None):
    y = np.asarray(y)
    if y.shape != (8, 64, 5) or not np.isin(y, (0, 1)).all():
        raise ValueError("Registered binary score tensor required")
    p = y.mean(axis=1)
    result = dict(network_seeds=list(NETWORKS), distributions=list(DISTRIBUTIONS),
        completion_counts=y.sum(axis=1).astype(int).tolist(), count_each=64,
        probabilities=p.tolist(), profiles=profiles(p), shifted_weights=[.25]*4,
        no_interventions=True, fixed_known_network_panel=True)
    if lengths is not None:
        lengths = np.asarray(lengths)
        if lengths.shape != y.shape or not np.issubdtype(lengths.dtype, np.integer) \
                or (lengths < 1).any() or (lengths > 500).any() or ((y == 1) & (lengths != 500)).any():
            raise ValueError("Duration tensor shape mismatch")
        result["mean_normalized_duration"] = (np.asarray(lengths)/500.).mean(axis=1).tolist()
    return result


def bounded_interval(mean, n=64, alpha=.05):
    if not 0 < alpha < 1 or n <= 0:
        raise ValueError("Invalid bounded-mean interval")
    p = np.asarray(mean, float)
    eps = float(np.sqrt(np.log(2/alpha)/(2*n)))
    return dict(alpha=alpha, radius=eps, lower=np.maximum(0., p-eps).tolist(),
        upper=np.minimum(1., p+eps).tolist(), sample_count=n,
        interpretation="Pointwise Hoeffding bound for independent bounded base draws; not simultaneous across all networks/distributions")


def sampled_bases(rng):
    return (np.arange(8)[:, None]+8*rng.integers(0, 8, (8, 8))).ravel()


def interval(values):
    a = np.asarray(values, float)
    return np.quantile(a, [.025, .975], axis=0).T.tolist()


def finite_correlation_interval(values):
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return dict(defined_resamples=len(finite), total_resamples=len(values),
                interval_95=interval(finite) if finite else None)


def combination_events(y):
    y = np.asarray(y)
    score_summary(y)
    return np.stack(((y[:, :, 0] == 1) & (y[:, :, 4] == 0),
                     (y[:, :, 0] == 0) & (y[:, :, 4] == 1),
                     (y[:, :, 1:4].min(axis=2) == 1) & (y[:, :, 4] == 0)), axis=2)


def detailed_profiles(y, lengths):
    y, lengths = np.asarray(y), np.asarray(lengths)
    score_summary(y, lengths)
    events = combination_events(y)
    strata = np.stack([y[:, s::8].sum(axis=1) for s in range(8)], axis=1)
    horizon = {}
    for h in (100, 250, 500):
        alive = (lengths >= h) & ~((y == 0) & (lengths <= h))
        horizon[str(h)] = dict(counts=alive.sum(axis=1).tolist(),
                               probabilities=alive.mean(axis=1).tolist(), count_each=64)
    return dict(network_seeds=list(NETWORKS), distributions=list(DISTRIBUTIONS),
        count_each=64, sign_order_v_theta_omega=[[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                                                [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]],
        sign_completion_counts=strata.tolist(), sign_count_each=8,
        sign_completion_probabilities=(strata/8.).tolist(),
        combination_names=["D0_pass_DC_fail", "D0_fail_DC_pass", "all_singles_pass_DC_fail"],
        combination_counts=events.sum(axis=1).tolist(), combination_probabilities=events.mean(axis=1).tolist(),
        conditional_D0_pass_denominator=y[:, :, 0].sum(axis=1).tolist(),
        mean_duration=lengths.mean(axis=1).tolist(), horizons=horizon,
        nested_prefixes={str(n): dict(count_each=n, probabilities=y[:, :n].mean(axis=1).tolist(),
            profiles=profiles(y[:, :n].mean(axis=1))) for n in (16, 32, 64)},
        descriptive_only=True, fixed_sign_weights=[.125]*8, no_prefix_stopping=True)


def failure_kind(final_state, failed):
    v = np.asarray(final_state, float)
    if v.shape != (4,) or not np.isfinite(v).all() or type(failed) is not bool:
        raise ValueError("Invalid terminal state")
    cart = bool(abs(v[0]) > 2.4)
    pole = bool(abs(v[2]) > 12*np.pi/180)
    if bool(cart or pole) != failed:
        raise ValueError("Terminal state disagrees with physical failure")
    return "both" if cart and pole else "cart" if cart else "pole" if pole else "horizon"


def evaluation(a, b, old, replicates=10000, seed=BOOTSTRAP_SEED, prior=None):
    a, b, old = np.asarray(a), np.asarray(b), np.asarray(old, float)
    score_summary(a)
    score_summary(b)
    profiles(old)
    if replicates <= 0:
        raise ValueError("Positive bootstrap count required")
    pa, pb = a.mean(axis=1), b.mean(axis=1)
    baselines = dict(old_D0=np.repeat(old[:, :1], 5, axis=1), old_same_distribution=old)
    if prior is not None:
        profiles(prior)
        baselines["GF1_A"] = np.asarray(prior, float)
    predictions = dict(A_formula=pa, **baselines)
    metrics = {}
    for name, pred in predictions.items():
        error = pred-pb
        combined_pred, combined_b = pred[:, 1:].mean(axis=1), pb[:, 1:].mean(axis=1)
        metrics[name] = dict(DC_mae=float(abs(error[:, 4]).mean()), DC_bias=float(error[:, 4].mean()),
            DC_max_abs=float(abs(error[:, 4]).max()), DC_signed_error=error[:, 4].tolist(),
            per_distribution_mae=abs(error).mean(axis=0).tolist(),
            combined_mae=float(abs(combined_pred-combined_b).mean()),
            worst_shift_mae=float(abs(pred[:, 1:].min(axis=1)-pb[:, 1:].min(axis=1)).mean()),
            gap_mae=float(abs((pred[:, 4]-pred[:, 0])-(pb[:, 4]-pb[:, 0])).mean()),
            DC_spearman=correlation(pred[:, 4], pb[:, 4]),
            combined_spearman=correlation(combined_pred, combined_b))
    rng = np.random.default_rng(seed)
    draws_a = np.empty((replicates, 8, 5))
    draws_b = np.empty_like(draws_a)
    strata_a = np.empty((replicates, 8, 8, 5))
    strata_b = np.empty_like(strata_a)
    event_a, event_b = combination_events(a), combination_events(b)
    combo_a = np.empty((replicates, 8, 3))
    combo_b = np.empty_like(combo_a)
    samples = {name: dict(DC_mae=[], DC_bias=[], combined_mae=[], worst_shift_mae=[], gap_mae=[],
                         per_distribution_mae=[], DC_spearman=[], combined_spearman=[])
               for name in predictions}
    for rep in range(replicates):
        ia, ib = sampled_bases(rng), sampled_bases(rng)
        sa, sb = a[:, ia], b[:, ib]
        qa, qb = sa.mean(axis=1), sb.mean(axis=1)
        strata_a[rep], strata_b[rep] = sa.reshape(8, 8, 8, 5).mean(axis=2), sb.reshape(8, 8, 8, 5).mean(axis=2)
        combo_a[rep], combo_b[rep] = event_a[:, ia].mean(axis=1), event_b[:, ib].mean(axis=1)
        draws_a[rep], draws_b[rep] = qa, qb
        for name, pred in dict(A_formula=qa, **baselines).items():
            e = pred-qb
            ca, cb = pred[:, 1:].mean(axis=1), qb[:, 1:].mean(axis=1)
            for key, value in dict(DC_mae=float(abs(e[:, 4]).mean()), DC_bias=float(e[:, 4].mean()),
                combined_mae=float(abs(ca-cb).mean()),
                worst_shift_mae=float(abs(pred[:, 1:].min(axis=1)-qb[:, 1:].min(axis=1)).mean()),
                gap_mae=float(abs((pred[:, 4]-pred[:, 0])-(qb[:, 4]-qb[:, 0])).mean()),
                per_distribution_mae=abs(e).mean(axis=0).tolist(), DC_spearman=correlation(pred[:, 4], qb[:, 4]),
                combined_spearman=correlation(ca, cb)).items():
                samples[name][key].append(value)
    for name in predictions:
        metrics[name]["bootstrap"] = {
            key: finite_correlation_interval(value) if "spearman" in key else interval(value)
            for key, value in samples[name].items()}
    paired = {}
    for name in baselines:
        difference = np.array(samples["A_formula"]["DC_mae"])-np.array(samples[name]["DC_mae"])
        paired[name] = dict(DC_mae_difference=metrics["A_formula"]["DC_mae"]-metrics[name]["DC_mae"],
            difference_95=interval(difference), negative_means_A_lower_error=True,
            combined_mae_difference=metrics["A_formula"]["combined_mae"]-metrics[name]["combined_mae"],
            combined_difference_95=interval(np.array(samples["A_formula"]["combined_mae"])-np.array(samples[name]["combined_mae"])))
    pairwise = []
    simultaneous_radius = float(np.sqrt(2*np.log(2*56/.05)/64))
    for i in range(8):
        for j in range(i+1, 8):
            da = draws_a[:, i, 4]-draws_a[:, j, 4]
            db = draws_b[:, i, 4]-draws_b[:, j, 4]
            ia, ib = interval(da), interval(db)
            pairwise.append(dict(networks=[NETWORKS[i], NETWORKS[j]],
                A_DC_difference=float(pa[i, 4]-pa[j, 4]), B_DC_difference=float(pb[i, 4]-pb[j, 4]),
                A_difference_95=ia, B_difference_95=ib,
                A_simultaneous_conservative=[max(-1., float(pa[i, 4]-pa[j, 4])-simultaneous_radius),
                                             min(1., float(pa[i, 4]-pa[j, 4])+simultaneous_radius)],
                B_simultaneous_conservative=[max(-1., float(pb[i, 4]-pb[j, 4])-simultaneous_radius),
                                             min(1., float(pb[i, 4]-pb[j, 4])+simultaneous_radius)],
                A_tied=bool(pa[i, 4] == pa[j, 4]), B_tied=bool(pb[i, 4] == pb[j, 4]),
                cross_block_direction_consistent=bool((pa[i, 4]-pa[j, 4])*(pb[i, 4]-pb[j, 4]) > 0),
                not_resolved_by_bootstrap=bool(ia[0] <= 0 <= ia[1] or ib[0] <= 0 <= ib[1]
                    or (pa[i, 4]-pa[j, 4])*(pb[i, 4]-pb[j, 4]) <= 0)))
    combined_a, combined_b = draws_a[:, :, 1:].mean(axis=2), draws_b[:, :, 1:].mean(axis=2)
    eps_diff = float(np.sqrt(.5*(1/64+1/64)*np.log(2/.05)))
    return dict(primary="DC mean absolute error across the fixed eight known networks", metrics=metrics,
        A_scores=score_summary(a), B_scores=score_summary(b), baseline_scores={k: v.tolist() for k, v in baselines.items()},
        paired_baseline_comparisons=paired, pairwise_DC_order=pairwise,
        sampling_uncertainty=dict(seed=seed, replicates=replicates, independently_resampled_blocks=True,
            shared_network_and_distribution_base_indices=True, resampled_network_identities=False,
            A_rate_bootstrap_95=np.quantile(draws_a, [.025, .975], axis=0).transpose(1, 2, 0).tolist(),
            B_rate_bootstrap_95=np.quantile(draws_b, [.025, .975], axis=0).transpose(1, 2, 0).tolist(),
            A_combined_bootstrap_95=np.quantile(combined_a, [.025, .975], axis=0).T.tolist(),
            B_combined_bootstrap_95=np.quantile(combined_b, [.025, .975], axis=0).T.tolist(),
            A_worst_shift_bootstrap_95=np.quantile(draws_a[:, :, 1:].min(axis=2), [.025, .975], axis=0).T.tolist(),
            B_worst_shift_bootstrap_95=np.quantile(draws_b[:, :, 1:].min(axis=2), [.025, .975], axis=0).T.tolist(),
            A_rate_conservative=bounded_interval(pa), B_rate_conservative=bounded_interval(pb),
            A_combined_conservative=bounded_interval(pa[:, 1:].mean(axis=1)),
            B_combined_conservative=bounded_interval(pb[:, 1:].mean(axis=1)),
            A_sign_rate_bootstrap_95=np.quantile(strata_a, [.025, .975], axis=0).transpose(1, 2, 3, 0).tolist(),
            B_sign_rate_bootstrap_95=np.quantile(strata_b, [.025, .975], axis=0).transpose(1, 2, 3, 0).tolist(),
            sign_count_each=8, sign_pointwise_conservative_radius=bounded_interval(0., n=8)["radius"],
            A_combination_bootstrap_95=np.quantile(combo_a, [.025, .975], axis=0).transpose(1, 2, 0).tolist(),
            B_combination_bootstrap_95=np.quantile(combo_b, [.025, .975], axis=0).transpose(1, 2, 0).tolist(),
            simultaneous_DC_pair_family_size=56, simultaneous_alpha=.05,
            simultaneous_DC_pair_radius=simultaneous_radius,
            A_minus_B_pointwise_conservative_radius=eps_diff,
            resolution_each_distribution=1/64, individual_intervals_not_simultaneous=True,
            bootstrap_zero_width_does_not_identify_population_rate=True),
        interpretation="Independent samples from frozen initial-state families; eight known networks; not a static structure score or cross-task theorem")

