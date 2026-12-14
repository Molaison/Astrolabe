"""Explicit, dimension-independent selection and pre-inference sequence limits."""
from __future__ import annotations
import math

DIRECTIONS = dict(interface_ipae=-1, interface_ipsae=1, interface_sc=1,
                  interface_holes=-1, interface_buns=-1)


def _finite_number(value):
    # JSON booleans compare equal to 0 and 1 but are not measurements.
    return type(value) in (int, float) and math.isfinite(value)


def validate_loss_receipt(record, required_terms):
    """Check a persisted Loss projection independently of the ranking policy."""
    loss = record.get("loss")
    if not isinstance(loss, dict):
        raise ValueError("Missing required Loss receipt")
    binding = loss.get("binding")
    if not isinstance(binding, dict) or any(
        not record.get(field) or binding.get(key) != record[field]
        for key, field in (("candidate_id", "candidate_identity"), ("system_id", "system_identity"),
                           ("request_id", "prediction_request_id"))
    ):
        raise ValueError("Beam Loss receipt belongs to a different candidate, system or request")
    publication = loss.get("publication")
    if (not isinstance(publication, dict) or publication.get("status") not in ("present", "partial")
            or not _finite_number(publication.get("weighted_score"))
            or not _finite_number(record.get("score")) or publication["weighted_score"] != record["score"]):
        raise ValueError("Beam objective differs from its published weighted score")
    measurements = loss.get("measurements")
    means = loss.get("mean")
    pending = publication.get("pending_terms")
    metrics = record.get("metrics")
    if not all(isinstance(row, dict) for row in (measurements, means, pending, metrics)):
        raise ValueError("Incomplete Loss measurement or publication mapping")
    for name in required_terms:
        term = measurements.get(name)
        aggregate = term.get("aggregate") if isinstance(term, dict) else None
        if (name in pending or not isinstance(aggregate, dict)
                or aggregate.get("term") != name or aggregate.get("scope") != "aggregate"
                or aggregate.get("status") != "present" or aggregate.get("object_id", "") is not None
                or not all(_finite_number(v) for v in (aggregate.get("value"), means.get(name), metrics.get(name)))
                or aggregate["value"] != metrics[name] or means[name] != metrics[name]):
            raise ValueError(f"Beam metric {name!r} differs from its Loss measurement")


def validate_score_record(record, *, require_score=True):
    """Validate a saved numeric projection before gates, deduplication or export."""
    inputs = record.get("inputs", {})
    if not isinstance(inputs, dict):
        raise ValueError("Invalid Beam input mapping")
    if "loss" in record or inputs.get("requires_loss_receipt") or record.get("requires_loss_receipt"):
        validate_loss_receipt(record, DIRECTIONS)
        return
    # Only historical flat records lack a binding and publication entirely.
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Beam record has no metric mapping")
    values = [metrics.get(name) for name in DIRECTIONS]
    if require_score or "score" in record:
        values.append(record.get("score"))
    if not all(_finite_number(value) for value in values):
        raise ValueError("Beam selection requires complete finite metrics")


def comparable_records(candidates, *, require_score=True):
    """The two selectors consume the same eligible measurements, not the same ordering."""
    context = None
    for record in candidates:
        if record.get("status") != "done" or not record.get("eligible", True):
            continue
        validate_score_record(record, require_score=require_score)
        current = record.get("comparison_context")
        if current is not None:
            if context is not None and current != context:
                raise ValueError("Beam records with different comparison contexts require reassessment")
            context = current
        yield record


def sequence_rejections(sequence, parent, root, excluded, max_total_mutations=None):
    if len(sequence) != len(parent) or len(sequence) != len(root):
        raise ValueError('Candidate/parent/root sequence lengths differ')
    reasons = []
    forbidden = set(excluded)
    if any(a != b and b in forbidden for a, b in zip(root, sequence)):
        reasons.append('excluded_amino_acid')
    if max_total_mutations is not None and sum(a != b for a,b in zip(root,sequence)) > max_total_mutations:
        reasons.append('total_mutation_limit')
    return reasons


def candidate_rejections(candidate, root_metrics, gates):
    """Configured exploration limits, not empirical claims about binding quality."""
    reasons = []
    for name, limit in (gates.get('geometry_max') or {}).items():
        value = float(candidate['geometry'][name])
        if not math.isfinite(value):
            raise ValueError('Nonfinite geometry')
        if value > float(limit):
            reasons.append(name)
    for name, factor in (gates.get('root_metric_max_ratio') or {}).items():
        if candidate['metrics'][name] > root_metrics[name] * float(factor):
            reasons.append(name)
    for name, factor in (gates.get('root_metric_min_ratio') or {}).items():
        if candidate['metrics'][name] < root_metrics[name] * float(factor):
            reasons.append(name)
    for name, delta in (gates.get('root_metric_max_delta') or {}).items():
        if candidate['metrics'][name] > root_metrics[name] + float(delta):
            reasons.append(name)
    return reasons


def pareto_select(candidates, width, holes_ranking='raw_sum', *, preserve_observations=False):
    """Nondominated fronts, then range-normalized crowding, then stable ID.

    Each metric's monotone positive affine rescaling preserves this order.
    Holes can use the explicitly requested native per-atom mean; raw sums stay recorded.
    """
    unique = {}
    for candidate in comparable_records(candidates, require_score=False):
        identity = candidate['id'] if preserve_observations else candidate['sequence']
        if identity not in unique or candidate['id'] < unique[identity]['id']:
            unique[identity] = candidate
    remaining = sorted(unique.values(), key=lambda c:c['id'])
    if holes_ranking not in {'raw_sum','per_atom'}:
        raise ValueError('Unknown holes ranking definition')
    def metric(candidate,name):
        if name=='interface_holes' and holes_ranking=='per_atom':
            details=candidate['holes']
            if details['atom_count']<1 or not math.isfinite(details['mean']):
                raise ValueError('Invalid native holes normalization')
            return details['mean']
        return candidate['metrics'][name]
    values = {c['id']:tuple(metric(c,m)*d for m,d in DIRECTIONS.items()) for c in remaining}
    def dominates(a,b):
        return all(x>=y for x,y in zip(a,b)) and any(x>y for x,y in zip(a,b))
    result = []
    rank = 0
    while remaining and len(result)<width:
        front = [c for c in remaining if not any(dominates(values[o['id']],values[c['id']])
                    for o in remaining if o['id']!=c['id'])]
        crowding = {c['id']:0.0 for c in front}
        for name in DIRECTIONS:
            ordered = sorted(front,key=lambda c:(metric(c,name),c['id']))
            low,high=metric(ordered[0],name),metric(ordered[-1],name)
            if high == low:
                continue
            crowding[ordered[0]['id']] += (metric(ordered[1],name)-low)/(high-low)
            crowding[ordered[-1]['id']] += (high-metric(ordered[-2],name))/(high-low)
            for i in range(1,len(ordered)-1):
                crowding[ordered[i]['id']] += (metric(ordered[i+1],name)-metric(ordered[i-1],name))/(high-low)
        for c in front:
            value = crowding[c['id']]
            c['selection'] = dict(pareto_front=rank,crowding_distance=value,holes_ranking=holes_ranking)
        result.extend(sorted(front,key=lambda c:(-crowding[c['id']],c.get('total_mutations',0),c['id']))[:width-len(result)])
        ids={c['id'] for c in front}
        remaining=[c for c in remaining if c['id'] not in ids]
        rank += 1
    return result
