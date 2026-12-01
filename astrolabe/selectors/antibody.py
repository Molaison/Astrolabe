"""Map numbered antibody-domain positions back to submitted sequence positions."""

from functools import lru_cache
from threading import Lock


_LOCK = Lock()
_IMGT = ((27, 38), (56, 65), (105, 117))
# AbNumber's region definitions in the named numbering scheme (inclusive).
_BOUNDS = {
    ("chothia", "H"): ((26, 32), (52, 56), (95, 102)),
    ("kabat", "H"): ((31, 35), (50, 65), (95, 102)),
    ("chothia", "L"): ((24, 34), (50, 56), (89, 97)),
    ("kabat", "L"): ((24, 34), (50, 56), (89, 97)),
}


@lru_cache(maxsize=1)
def _numberer():
    from anarcii import Anarcii

    return Anarcii(cpu=True, ncpu=1, mode="speed")


@lru_cache(maxsize=256)
def cdr_positions(sequence, scheme, backend):
    if backend == "anarcii":
        if scheme == "north":
            raise ValueError("North CDR boundaries require backend='abnumber'")
        with _LOCK:
            numberer = _numberer()
            result = numberer.number({"query": sequence})
            if scheme != "imgt":
                result = numberer.to_scheme(scheme)
        domain = result["query"]
        numbered = domain.get("numbering")
        start = domain.get("query_start")
        chain_type = domain.get("chain_type")
        if not numbered or start is None or chain_type not in {"H", "K", "L"}:
            raise ValueError("ANARCII did not identify an antibody variable domain")
        bounds = _IMGT if scheme == "imgt" else _BOUNDS[(scheme, "H" if chain_type == "H" else "L")]
        rows = [(number, aa) for (number, _insertion), aa in numbered if aa != "-"]
        if sequence[start : start + len(rows)] != "".join(aa for _, aa in rows):
            raise ValueError("ANARCII numbering does not map exactly onto the query sequence")
        return tuple(
            (loop, index + start + 1)
            for index, (number, _) in enumerate(rows)
            for loop, (first, last) in enumerate(bounds, start=1)
            if first <= number <= last
        )

    from abnumber import Chain

    chain = Chain(sequence, scheme="chothia" if scheme == "north" else scheme, cdr_definition=scheme)
    start = sequence.find(chain.seq)
    if start < 0 or sequence.find(chain.seq, start + 1) != -1:
        raise ValueError("AbNumber variable domain does not map uniquely onto the query sequence")
    return tuple(
        (loop, index + start + 1)
        for index, (position, _) in enumerate(chain)
        for loop, region in enumerate((chain.cdr1_dict, chain.cdr2_dict, chain.cdr3_dict), start=1)
        if position in region
    )
