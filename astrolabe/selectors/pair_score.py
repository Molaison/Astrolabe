"""Select physical residues from a registered pair-score observation."""

import math


def pair_score(evaluator, *, metric, options, chain, partner_chain, minimum):
    # Ranking/thresholding belongs to the Selector, not the score provider.
    # Combine both directed observations for each physical pair if present.
    from astrolabe.evaluators.pair_scores import PairScoreRegistry

    if type(minimum) not in (int, float) or not math.isfinite(minimum):
        raise ValueError("pair_score.minimum must be finite")
    context = evaluator.context
    result = set()
    used = False
    for name, path in context.structures.items():
        left = context.by_chain.get((name, chain))
        right = context.by_chain.get((name, partner_chain))
        if left is None or right is None:
            continue
        observed = PairScoreRegistry.measure(metric, path, options)
        counts = {}
        mapped = []
        sequences = {}
        for key, aa in observed.residues:
            author_chain, _, _ = key.partition(":")
            counts[author_chain] = counts.get(author_chain, 0) + 1
            sequences.setdefault(author_chain, []).append(aa)
            mapped.append((author_chain, counts[author_chain]))
        if any("".join(sequences.get(candidate.name, ())) != candidate.sequence for candidate in (left, right)):
            raise ValueError("Pair-score axes do not encode the selected physical chain sequences")
        sums = {}
        for i, j, value in observed.pairs:
            first, second = sorted((i, j))
            sums[first, second] = sums.get((first, second), 0.0) + value
        for (i, j), value in sums.items():
            first, second = mapped[i], mapped[j]
            if value >= minimum and {first[0], second[0]} == {chain, partner_chain}:
                for author, position in (first, second):
                    if author == chain:
                        result.add(left.site(position))
        used = True
    if not used:
        raise ValueError(f"pair_score requires evaluated chains {chain!r} and {partner_chain!r}")
    return result
