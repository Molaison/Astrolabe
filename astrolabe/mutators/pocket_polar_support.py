"""Index donor H and acceptor coordinates once per parent rotamer bank."""
import numpy as np
from scipy.spatial import cKDTree

from astrolabe.mutators.pocket_targets import geometric_hbonds


def _length(x):
    return np.sqrt(np.einsum('ij,ij->i', x, x))


def _cosine(x, y):
    denominator = _length(x) * _length(y)
    return np.divide(np.einsum('ij,ij->i', x, y), denominator,
                     out=np.ones_like(denominator), where=denominator > 1e-12)


class PolarSupportIndex:
    """Return all directional support edges with the scalar diagnosis cutoffs.

    The scalar owner resolves floating point ties. Chemistry and atom exclusions
    remain attached to the physical source records, including shared atom IDs.
    """

    def __init__(self, nodes, polar_by_node):
        self.bank = [(key, atom) for key, atoms in polar_by_node.items() for atom in atoms.values()]
        self.sites = np.asarray([nodes[key]['position'] for key, _ in self.bank], dtype=int)
        self.coordinates = np.array([atom['coordinates'] for _, atom in self.bank], float).reshape(-1, 3)
        self.acceptors = np.array([i for i, (_, atom) in enumerate(self.bank)
                                   if 'acceptor' in atom['roles']], dtype=int)
        donors = [(i, h) for i, (_, atom) in enumerate(self.bank)
                  if 'donor' in atom['roles'] for h in atom['hydrogens']]
        self.donors = np.array([i for i, _ in donors], dtype=int)
        self.hydrogens = np.array([h for _, h in donors], float).reshape(-1, 3)
        self.acceptor_tree = cKDTree(self.coordinates[self.acceptors])
        self.hydrogen_tree = cKDTree(self.hydrogens)
        degree = max((len(atom['heavy_neighbors']) for _, atom in self.bank), default=0)
        self.neighbors = np.full((len(self.bank), degree, 3), np.nan)
        for i, (_, atom) in enumerate(self.bank):
            if atom['heavy_neighbors']:
                self.neighbors[i, :len(atom['heavy_neighbors'])] = atom['heavy_neighbors']

    def _edges(self, atom, site, *, donor):
        xyz = np.asarray(atom['coordinates'], float)
        points = atom['hydrogens'] if donor else [xyz]
        tree = self.acceptor_tree if donor else self.hydrogen_tree
        for point in points:
            hits = np.asarray(tree.query_ball_point(point, 2.6+1e-10), dtype=int)
            indices = (self.acceptors if donor else self.donors)[hits]
            other_site = self.sites[indices] != site
            indices, hits = indices[other_site], hits[other_site]
            if not len(indices):
                continue
            other = self.coordinates[indices]
            fixed = np.broadcast_to(xyz, other.shape)
            if donor:
                d, a = fixed, other
                h = np.broadcast_to(point, other.shape)
                neighbor_sets = self.neighbors[indices]
            else:
                d, a = other, fixed
                h = self.hydrogens[hits]
                neighbors = np.asarray(atom['heavy_neighbors'], float).reshape(-1, 3)
                neighbor_sets = np.broadcast_to(neighbors, (len(hits), *neighbors.shape))
            da, ha = _length(d-a), _length(h-a)
            cosine = _cosine(d-h, a-h)
            keep = (da <= 3.5) & (ha <= 2.6) & (cosine <= -.5)
            boundary = (np.abs(da-3.5) < 1e-10) | (np.abs(ha-2.6) < 1e-10) | (np.abs(cosine+.5) < 1e-10)
            for column in range(neighbor_sets.shape[1]):
                neighbor = neighbor_sets[:, column, :]
                present = np.isfinite(neighbor[:, 0])
                angle = _cosine(neighbor-a, h-a)
                keep &= ~present | (angle <= 0.)
                boundary |= present & (np.abs(angle) < 1e-10)
            for offset in np.flatnonzero(keep | boundary):
                key, partner = self.bank[indices[offset]]
                if (atom['id'] == partner['id'] or partner['id'] in atom.get('excluded_partner_ids', ())
                        or atom['id'] in partner.get('excluded_partner_ids', ())):
                    continue
                if boundary[offset] and not geometric_hbonds([atom, partner])[0]:
                    continue
                yield key

    def partners(self, atom, position):
        matches = set()
        if 'donor' in atom['roles']:
            matches.update(self._edges(atom, position, donor=True))
        if 'acceptor' in atom['roles']:
            matches.update(self._edges(atom, position, donor=False))
        return sorted(matches)
