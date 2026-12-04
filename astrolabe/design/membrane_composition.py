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

