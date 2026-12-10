"""Immutable, disk-backed Designer placements; never enumerate the combination space."""
from __future__ import annotations

from bisect import bisect_right
from contextlib import closing
from itertools import accumulate, groupby
import json
import math
from pathlib import Path
import sqlite3

import numpy as np


class PlacementBank:
    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def write(cls, path, placements):
        # A scan has a private UUID directory. Publish a bank only after COMMIT.
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE placements(path TEXT PRIMARY KEY, pos INTEGER, residue INTEGER, "
                       "aa TEXT, score REAL, atoms TEXT, sampling_key TEXT) WITHOUT ROWID")
            for placement, names, coords, radii in placements:
                db.execute("INSERT INTO placements VALUES(?,?,?,?,?,?,?)", (
                    placement["placement_path"], placement["position"], placement["residue_number"],
                    placement["to"], placement["template_c_score"],
                    json.dumps([placement, names, coords.tolist(), radii.tolist()], allow_nan=False),
                    placement.get("sampling_key", placement["placement_path"]),
                ))
        return cls(path)

    def connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, check_same_thread=False)


class WeightedSites:
    """Resident O(receptor sites × identities) metadata, SQLite-backed inverse CDFs.

    Each Designer residue directory is a contiguous run in the canonical path
    order. Select a placement, remove its entire site, repeat. No site-first
    bias: a site's mass is the sum of the individual eligible placement weights.
    """
    def __init__(self, bank, positions, excluded):
        self.db = bank.connect()
        try:
            self._index(positions, excluded)
        except BaseException:
            self.close()
            raise

    def _index(self, positions, excluded):
        db = self.db
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA temp.cache_size=-2048")
        self.count, = db.execute("SELECT count(*) FROM placements").fetchone()
        db.execute("CREATE TEMP TABLE allowed(residue INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO allowed VALUES(?)", ((n,) for n in positions))
        db.execute("CREATE TEMP TABLE blocked(aa TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO blocked VALUES(?)", ((aa,) for aa in excluded))
        joined = " FROM placements JOIN allowed USING(residue)"
        condition = " WHERE aa NOT IN (SELECT aa FROM blocked)"
        eligible = joined + condition
        top, = db.execute("SELECT MAX(score)" + eligible).fetchone()
        db.execute("CREATE TEMP TABLE cdf(pos INTEGER, mass REAL, path TEXT,"
                   " PRIMARY KEY(pos, mass, path)) WITHOUT ROWID")
        self.sites = {}
        self.identities = {}
        # Compact placement IDs are content hashes and need not sort by site.
        # Group by each site's first key; this also preserves legacy PDB order.
        columns = {row[1] for row in db.execute("PRAGMA table_info(placements)")}
        order_key = "sampling_key" if "sampling_key" in columns else "path"
        db.execute("CREATE TEMP TABLE site_order AS SELECT pos,MIN(" + order_key + ") AS first_path"
                   + eligible + " GROUP BY pos")
        rows = db.execute("SELECT pos,aa,path,score" + joined
                          + " JOIN site_order USING(pos)" + condition + " ORDER BY first_path," + order_key + ",path")
        with db:
            for pos, group in groupby(rows, key=lambda row: row[0]):
                mass = 0.
                aas = set()
                for _, aa, path, score in group:
                    mass += math.exp(max(-30., score - top))
                    db.execute("INSERT INTO cdf VALUES(?,?,?)", (pos, mass, path))
                    aas.add(aa)
                if pos in self.sites:
                    raise ValueError("Designer placement position has multiple residue directories")
                self.sites[pos] = mass
                self.identities[pos] = aas

    def close(self):
        self.db.close()

    def space_size(self, cap):
        counts = [1] + [0] * cap
        for aas in self.identities.values():
            for n in range(cap, 0, -1):
                counts[n] += counts[n-1] * len(aas)
        return sum(counts[1:])

    def draw(self, rng, size):
        remaining = dict(self.sites)
        selected = []
        for _ in range(size):
            cumulative = list(accumulate(remaining.values()))
            offset = rng.random() * cumulative[-1]
            index = min(bisect_right(cumulative, offset), len(remaining) - 1)
            pos = tuple(remaining)[index]
            mass = remaining.pop(pos)
            local = min(offset - (cumulative[index-1] if index else 0.), math.nextafter(mass, 0.))
            row, = self.db.execute(
                "SELECT atoms FROM placements WHERE path=(SELECT path FROM cdf "
                "WHERE pos=? AND mass>? ORDER BY mass,path LIMIT 1)", (pos, local)
            ).fetchone()
            placement, names, coords, radii = json.loads(row)
            selected.append((placement, tuple(names), np.array(coords).reshape(-1, 3), np.array(radii)))
        return selected
