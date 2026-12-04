"""Count-based acceptance and inverse logit bias for membrane windows."""

import math


def projected_count_range(fraction, total, fixed, mutable, minimum, tolerance):
    """Return the natural count, projected center and bounds, and soft target."""
    nominal = math.floor(fraction * total + 0.5)
    lower = max(minimum, nominal - tolerance)
    center = max(minimum, nominal)
    upper = min(total, max(center, nominal + tolerance))
    maximum = fixed + mutable
    limited = fixed > upper or maximum < lower
    lower, center, upper = (
        min(maximum, max(fixed, count)) for count in (lower, center, upper)
    )
    # Fit a finite logit at the edges of the attainable range.
    expected = min(maximum - 0.25, max(fixed + 0.25, minimum, fraction * total)) if mutable else fixed
    return nominal, center, (lower, upper), expected / total, limited


def composition_count_penalty(count, center, bounds):
    lower, upper = bounds
    width = center - lower if count <= center else upper - center
    distance = abs(count - center)
    if distance <= width:
        return distance / max(1, width)
    return 1 + (distance - width) / max(1, width)


def fit_inverse_bias(context, temperature, masks, columns, profiles, fractions,
                     soft_before, soft_targets, errors, observed, totals, tolerance,
                     active, replay, *, fixed_counts, composition_sizes,
                     report_natural_shifts=False):
    """Fit directional changes in additive logits using frozen decoding contexts."""
    from scipy.optimize import brentq, least_squares
    from scipy.special import expit, logit

    def clip(fraction):
        return min(1 - 1e-12, max(1e-12, fraction))

    def invert(key, target):
        mutable_count = int(masks[key].sum())
        if not mutable_count:
            return None
        target = (target * composition_sizes[key] - fixed_counts[key]) / mutable_count
        column = columns[key]
        site_logits = context[:, masks[key]]
        others = [index for index in range(context.shape[-1]) if index != column]
        odds = site_logits[..., column] - site_logits[..., others].logsumexp(-1)
        scales = profiles[key]
        varying = scales > 0
        fixed_probability = float(odds[:, ~varying].sigmoid().sum()) / odds.numel()
        maximum = fixed_probability + float(varying.sum()) / scales.numel()
        if not fixed_probability < target < maximum:
            return None
        adjustable_target = (target - fixed_probability) / (maximum - fixed_probability)
        shifts = (logit(adjustable_target) - odds[:, varying]) / scales[varying]

        def mismatch(step):
            return float((odds + step * scales).sigmoid().mean()) - target

        return brentq(mismatch, float(shifts.min()) - 1, float(shifts.max()) + 1)

    goal = dict(soft_before)
    starts = []
    for key in active:
        goal[key] = clip(soft_targets[key])
        if errors[key] * (goal[key] - soft_before[key]) <= 0:
            edge = 0.5 / totals[key]
            current = min(1 - edge, max(edge, observed[key]))
            goal[key] = clip(float(expit(
                logit(clip(soft_before[key])) + logit(goal[key]) - logit(current)
            )))
        size = composition_sizes[key]
        minimum = fixed_counts[key] / size
        maximum = (fixed_counts[key] + int(masks[key].sum())) / size
        goal[key] = min(maximum - 1e-12, max(minimum + 1e-12, goal[key]))
        start = invert(key, goal[key])
        if start is None:
            raise ValueError(f"Bias profile cannot reach the probability target for {key}.")
        starts.append(start)

    delta = dict.fromkeys(masks, 0.0)
    if active:
        def residual(steps):
            projected = replay(dict(zip(active, steps * temperature)))
            return [(projected[key] - goal[key]) / tolerance[key] for key in active]

        fit = least_squares(
            residual, starts, ftol=1e-11, xtol=1e-11, gtol=1e-11,
            bounds=(
                [0.0 if errors[key] > 0 else -math.inf for key in active],
                [math.inf if errors[key] > 0 else 0.0 for key in active],
            ),
        )
        if not fit.success:
            raise ValueError(f"Inverse bias response fit did not finish: {fit.message}")
        delta.update({key: float(step * temperature) for key, step in zip(active, fit.x)})
    natural_shifts = {}
    if report_natural_shifts:
        for key, fraction in fractions.items():
            step = invert(key, clip(fraction))
            natural_shifts[key] = None if step is None else float(step * temperature)
    return delta, goal, natural_shifts


def sampling_entropy(probabilities):
    """Mean and tail uncertainty of the actual amino-acid sampling distribution."""
    import torch

    entropy = -torch.special.xlogy(probabilities, probabilities).sum(dim=-1)
    mean = float(entropy.mean())
    return {
        "entropy_mean_nats": mean,
        "entropy_p90_nats": float(entropy.reshape(-1).quantile(0.9)),
        "predictive_perplexity": math.exp(mean),
    }

def project_layer_counts(features, allowed, natural_counts, layer_sizes, window_bounds):
    """Minimize mean layer TV on the integer count grid, subject to the window limits."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix, eye, hstack, vstack

    site_features = features.swapaxes(0, 1).reshape(len(allowed), -1)
    _, representatives, multiplicity = np.unique(
        np.column_stack((site_features, allowed)), axis=0, return_index=True, return_counts=True,
    )
    group, aa = np.nonzero(allowed[representatives])
    n_assignments = len(group)
    n_layer_counts = natural_counts.size
    site_count = csr_matrix(
        (np.ones(n_assignments), (group, np.arange(n_assignments))),
        shape=(len(multiplicity), n_assignments),
    )
    design_counts = csr_matrix(features[:, representatives[group], aa])
    layer_count = design_counts[:n_layer_counts]
    window_count = design_counts[n_layer_counts:]
    # Counts are integers. The secant joining the two nearest integers
    # preserves their errors and tightens the continuous relaxation.
    target = natural_counts.ravel()
    floor = np.floor(target)
    fraction = target - floor
    slope = 1 - 2 * fraction
    matrix = vstack([
        hstack([site_count, csr_matrix((site_count.shape[0], n_layer_counts))]),
        hstack([window_count, csr_matrix((window_count.shape[0], n_layer_counts))]),
        hstack([layer_count, -eye(n_layer_counts)]),
        hstack([-layer_count, -eye(n_layer_counts)]),
        hstack([layer_count.multiply(slope[:, None]), -eye(n_layer_counts)]),
    ], format="csc")
    lower = np.r_[multiplicity, window_bounds[:, 0], np.full(3 * n_layer_counts, -np.inf)]
    upper = np.r_[multiplicity, window_bounds[:, 1], target, -target, slope * floor - fraction]
    result = milp(
        c=np.r_[np.zeros(n_assignments),
                np.repeat(0.5 / layer_sizes, natural_counts.shape[1])],
        integrality=np.r_[np.ones(n_assignments), np.zeros(n_layer_counts)],
        bounds=Bounds(0, np.r_[multiplicity[group], np.full(n_layer_counts, np.inf)]),
        constraints=LinearConstraint(matrix, lower, upper),
    )
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(f"Joint membrane composition projection failed: {result.message}")
    assignment = np.rint(result.x[:n_assignments])
    counts = np.asarray(design_counts @ assignment, dtype=int)
    windows = counts[n_layer_counts:]
    if (not np.array_equal(site_count @ assignment, multiplicity)
            or np.any(windows < window_bounds[:, 0]) or np.any(windows > window_bounds[:, 1])):
        raise RuntimeError("Joint membrane projection returned an invalid integer solution.")
    return counts


def assign_layer_counts(context, features, allowed, target_counts):
    """Find the most supported site allocation of the jointly projected counts."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.special import logsumexp
    from scipy.sparse import csr_matrix, vstack

    log_probs = context - logsumexp(context, axis=-1, keepdims=True)
    log_mean = logsumexp(log_probs, axis=0) - math.log(len(context))
    site, aa = np.nonzero(allowed)
    one_per_site = csr_matrix(
        (np.ones(len(site)), (site, np.arange(len(site)))), shape=(len(allowed), len(site)),
    )
    composition = csr_matrix(features[:, site, aa])
    counts = np.r_[np.ones(len(allowed)), target_counts]
    matrix = vstack((one_per_site, composition), format="csc")
    result = milp(
        c=-log_mean[site, aa], integrality=np.ones(len(site)), bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, counts, counts),
    )
    if not result.success:
        raise RuntimeError(f"Membrane composition bias allocation failed: {result.message}")
    selected = np.rint(result.x).astype(bool)
    if not np.array_equal(matrix @ selected.astype(float), counts):
        raise RuntimeError("Membrane composition bias allocation returned invalid counts.")
    return aa[selected]


def fit_layer_bias(context, guide, temperature, target_probability):
    """Calibrate finite soft biases for a guide derived from joint layer counts."""
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import expit, logit, logsumexp

    sites = np.arange(len(guide))
    competitors = context.copy()
    competitors[:, sites, guide] = -np.inf
    odds = context[:, sites, guide] - logsumexp(competitors, axis=-1)
    shift = np.zeros_like(context[0])
    for site, column in enumerate(guide):
        site_odds = odds[:, site]
        if expit(site_odds).mean() >= target_probability:
            continue
        upper = float(logit(target_probability) - site_odds.min()) + 1
        step = brentq(lambda value: expit(site_odds + value).mean() - target_probability, 0, upper)
        shift[site, column] = step
    shifted = context + shift
    expected = np.exp(shifted - logsumexp(shifted, axis=-1, keepdims=True)).mean(axis=0)
    return shift * temperature, expected
