"""Conservative full-library indexing and exact six-anchor batch fits.

Each cross-anchor distance changes by at most sqrt(12)*e when RMSD <= e.
Their nine squared changes sum to <= 36*e**2: the K(3,3) cross-edge
Laplacian has largest eigenvalue 6 and squared anchor error <= 6*e**2.
Target bounds are necessary conditions, never ranks or top-k caps.
"""
from functools import lru_cache
from collections import OrderedDict
import copy
import threading
from pathlib import Path
import math
import hashlib
import json
import os
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree

from astrolabe.mutators import vdm_geometry as geometry


def _partner_roles(target):
    return (2 if 'donor' in target['roles'] else 0) | (1 if 'acceptor' in target['roles'] else 0)


def _radial_possible(features, anchors, target, threshold):
    def within(point, radius):
        distances = np.linalg.norm(anchors-point, axis=1)
        residual = np.maximum(np.abs(features-distances)-radius, 0.)
        return np.sum(residual*residual, axis=-1) <= threshold
    allowed = within(target['coordinates'], 3.5)
    if _partner_roles(target) == 2 and target.get('hydrogens'):
        hydrogen_allowed = np.zeros_like(allowed)
        for hydrogen in target['hydrogens']:
            hydrogen_allowed |= within(hydrogen, 2.6)
        allowed &= hydrogen_allowed
    return allowed


class PairDistanceIndex:
    """Source arrays are static; request identities/targets are not cached."""

    def __init__(self, pairs):
        started = time.monotonic()
        metadata, anchors, points, masks, endpoints, identities = [], [], [], [], [], []
        for index, pair in pairs.items():
            edges = geometry._edges(pair)
            if not edges:
                continue
            roles = geometry._library_roles(pair)
            anchors.append([pair[role]['backbone'][a] for role in roles for a in geometry.BACKBONE])
            polar_points, polar_masks, polar_endpoints = [], [], []
            for endpoint, role in enumerate(roles):
                unit = pair[role]
                donors = set(geometry.HYDROGEN_PARENT.get(unit['aa'], {}).values())
                acceptors = set(geometry.ACCEPTORS.get(unit['aa'], ()))
                for name in sorted(donors | acceptors):
                    if name in unit['sidechain']:
                        polar_points.append(unit['sidechain'][name])
                        polar_masks.append((1 if name in donors else 0) | (2 if name in acceptors else 0))
                        polar_endpoints.append(endpoint)
            points.append(polar_points)
            masks.append(polar_masks)
            endpoints.append(polar_endpoints)
            identities.append([pair[role]['aa'] for role in roles])
            metadata.append((index, roles, edges))
        count = len(metadata)
        base = np.asarray(anchors, dtype=float).reshape(count, 6, 3)
        self.anchors = np.empty((2*count, 6, 3), dtype=float)
        self.anchors[::2] = base
        self.anchors[1::2] = base[:, [3, 4, 5, 0, 1, 2]]
        self.centers = self.anchors.mean(axis=1)
        self.centered = self.anchors-self.centers[:, None, :]
        self.identities = np.empty((2*count, 2), dtype='<U1')
        self.identities[::2] = np.asarray(identities).reshape(count, 2)
        self.identities[1::2] = self.identities[::2, ::-1]
        self.records = []
        for i, (index, roles, edges) in enumerate(metadata):
            self.records.append((index, roles, self.anchors[2*i], edges))
            self.records.append((index, roles[::-1], self.anchors[2*i+1], edges))
        self.descriptors = np.linalg.norm(
            self.anchors[:, :3, None, :]-self.anchors[:, None, 3:, :], axis=-1).reshape(-1, 9)
        self.tree = cKDTree(self.descriptors)
        width = max((len(p) for p in points), default=0)
        polar = np.zeros((count, width, 3), dtype=float)
        roles_array = np.zeros((count, width), dtype=np.uint8)
        endpoint_array = np.zeros((count, width), dtype=np.uint8)
        for i, (coords, bits, ends) in enumerate(zip(points, masks, endpoints)):
            if coords:
                polar[i, :len(coords)] = coords
                roles_array[i, :len(coords)] = bits
                endpoint_array[i, :len(coords)] = ends
        self.polar_distances = np.empty((2*count, width, 6), dtype=float)
        distances = np.linalg.norm(polar[:, :, None, :]-base[:, None, :, :], axis=-1)
        distances[roles_array == 0] = np.inf
        self.polar_distances[::2] = distances
        self.polar_distances[1::2] = distances[:, :, [3, 4, 5, 0, 1, 2]]
        self.polar_roles = np.repeat(roles_array, 2, axis=0)
        self.polar_endpoints = np.repeat(endpoint_array, 2, axis=0)
        self.polar_endpoints[1::2] = 1-self.polar_endpoints[1::2]
        source_cb = np.asarray([[pairs[i][role]['sidechain']['CB'] for role in roles]
                                for i, roles, _ in metadata], dtype=float).reshape(count, 2, 3)
        self.cb_coordinates = np.empty((2*count, 2, 3), dtype=float)
        self.cb_coordinates[::2] = source_cb
        self.cb_coordinates[1::2] = source_cb[:, ::-1]
        ca = self.anchors[:, [1, 4], :]
        cb_vectors = self.cb_coordinates-ca
        self.cb_lengths = np.linalg.norm(cb_vectors, axis=2)
        nc_vectors = self.anchors[:, [0, 2, 3, 5], :].reshape(-1, 2, 2, 3)-ca[:, :, None, :]
        denominator = np.linalg.norm(nc_vectors, axis=3)*self.cb_lengths[:, :, None]
        cosine = np.einsum('neai,nei->nea', nc_vectors, cb_vectors)/np.maximum(denominator, 1e-12)
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        self.cb_angles = np.where(denominator > 1e-12, angles, np.inf)
        self.build_seconds = time.monotonic()-started

    @staticmethod
    def descriptor(anchors):
        anchors = np.asarray(anchors, dtype=float)
        return np.linalg.norm(anchors[:3, None, :]-anchors[None, 3:, :], axis=-1).ravel()

    @staticmethod
    def _query_input(anchors, max_backbone_rmsd):
        anchors = np.asarray(anchors, dtype=float)
        if anchors.shape != (6, 3) or not np.isfinite(anchors).all():
            raise ValueError('pair query requires six finite N/CA/C anchor coordinates')
        if not np.isfinite(max_backbone_rmsd) or max_backbone_rmsd <= 0:
            raise ValueError('pair query RMSD must be finite and positive')
        return anchors

    def _candidate_ids(self, anchors, max_backbone_rmsd, *, site_types=None,
                       site_keys=None, target_atoms=None, removal_targets=None,
                       mutable_endpoints=(True, True), _target_prefilter=None):
        start = time.monotonic()
        descriptor = self.descriptor(anchors)
        ids = np.asarray(self.tree.query_ball_point(descriptor,
            math.sqrt(12)*max_backbone_rmsd+1e-8, p=np.inf, return_sorted=True), dtype=int)
        counts = {'index_oriented_records': len(self.records),
                  'index_box_candidates': len(ids)}
        if len(ids):
            difference = self.descriptors[ids]-descriptor
            ids = ids[np.sum(difference*difference, axis=1) <= 36*max_backbone_rmsd**2+1e-7]
        counts['index_distance_candidates'] = len(ids)
        if site_types is not None and len(ids):
            keep = np.ones(len(ids), dtype=bool)
            for endpoint, allowed in enumerate(site_types):
                if allowed is not None:
                    keep &= np.isin(self.identities[ids, endpoint], allowed)
            ids = ids[keep]
        counts['index_identity_candidates'] = len(ids)
        counts['index_distance_seconds'] = time.monotonic()-start
        start = time.monotonic()
        # A changed/repacked target no longer has its old atom obligation.
        removal = bool(removal_targets and site_keys and
                       any(key in removal_targets for key in site_keys))
        counts['index_full_target_seconds'] = 0.
        if target_atoms is not None and len(ids) and not removal:
            if _target_prefilter is not None:
                ids, prefilter_counts = _target_prefilter(anchors, max_backbone_rmsd, ids, mutable_endpoints)
                counts.update(prefilter_counts)
            else:
                full_start = time.monotonic()
                ids = self._target_ids(ids, anchors, max_backbone_rmsd,
                                       target_atoms, mutable_endpoints)
                counts['index_full_target_seconds'] = time.monotonic()-full_start
        counts['index_target_candidates'] = len(ids)
        counts['index_target_seconds'] = time.monotonic()-start
        return ids, counts

    def _target_ids(self, ids, anchors, max_backbone_rmsd, targets, mutable_endpoints):
        if len(mutable_endpoints) != 2:
            raise ValueError('mutable_endpoints must contain two booleans')
        needed = np.zeros(len(ids), dtype=bool)
        roles = self.polar_roles[ids]
        mutable = np.asarray(mutable_endpoints, dtype=bool)[self.polar_endpoints[ids]]
        threshold = 6*max_backbone_rmsd**2+1e-7
        for target in targets:
            row, atom = np.nonzero(mutable & ((roles & _partner_roles(target)) != 0) & ~needed[:, None])
            features = self.polar_distances[ids[row], atom]
            valid = _radial_possible(features, anchors, target, threshold)
            needed[row[valid]] = True
        return ids[needed]

    def _attachment_mask(self, ids, rotations, translations, anchors, limits):
        """Vectorized original _attachment_ok for template endpoints only.

        Fixed/repacked endpoints use their native final-coordinate validation.
        The 1e-10 guard only broadens the early predicate near roundoff; native
        scalar attachment validation remains authoritative for acceptance.
        """
        flags = limits['template_endpoints']
        if len(flags) != 2:
            raise ValueError('template_endpoints must contain two booleans')
        placed = np.einsum('nei,nij->nej', self.cb_coordinates[ids], rotations)+translations[:, None, :]
        ca = anchors[[1, 4], :]
        cb_vectors = placed-ca
        lengths = np.linalg.norm(cb_vectors, axis=2)
        nc_vectors = anchors[[0, 2, 3, 5], :].reshape(2, 2, 3)-ca[:, None, :]
        denominator = np.linalg.norm(nc_vectors, axis=2)[None, :, :]*lengths[:, :, None]
        cosine = np.einsum('eai,nei->nea', nc_vectors, cb_vectors)/np.maximum(denominator, 1e-12)
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        angle_delta = np.abs(angles-self.cb_angles[ids])
        valid = np.ones(len(ids), dtype=bool)
        for endpoint, template in enumerate(flags):
            if template:
                valid &= np.abs(lengths[:, endpoint]-self.cb_lengths[ids, endpoint]) <= limits['max_ca_cb_length_delta']+1e-10
                valid &= np.all((denominator[:, endpoint] > 1e-12) & np.isfinite(angle_delta[:, endpoint]) &
                    (angle_delta[:, endpoint] <= limits['max_ca_cb_angle_delta_degrees']+1e-10), axis=1)
        return valid

    def query(self, anchors, max_backbone_rmsd, **kwargs):
        """Return a conservative superset in original library/orientation order."""
        anchors = self._query_input(anchors, max_backbone_rmsd)
        ids, _ = self._candidate_ids(anchors, max_backbone_rmsd, **kwargs)
        return [self.records[i] for i in ids]

    @staticmethod
    def _rotation_possible(xc, tc, covariance, max_backbone_rmsd):
        """Reject only when no proper rotation can meet the six-anchor RMSD.

        For singular values a >= b >= abs(c), sign(c) = sign(det(M)), the
        four rotation quaternion eigenvalues are a+b+c, a-b-c, -a+b-c and
        -a-b+c. All but the first are <= a <= ||M||_F. Above that bound,
        the characteristic polynomial is positive iff the requested trace
        exceeds the maximum. Its coefficients use ||M||_F, det(M), and the
        squared Frobenius norm of its cofactors. Roundoff and degenerate
        boundaries fall through to the original float64 SVD.
        """
        scale = np.einsum('nij,nij->n', xc, xc) + np.sum(tc*tc)
        x = .5*(scale-6*max_backbone_rmsd**2)
        delta = x*x-np.einsum('nij,nij->n', covariance, covariance)
        a, b, c, d, e, f, g, h, i = covariance.reshape(-1, 9).T
        p, q, r = e*i-f*h, f*g-d*i, d*h-e*g
        det = a*p+b*q+c*r
        cof = (p*p+q*q+r*r+(c*h-b*i)**2+(a*i-c*g)**2+(b*g-a*h)**2+
               (b*f-c*e)**2+(c*d-a*f)**2+(a*e-b*d)**2)
        poly = delta*delta-4*cof-8*det*x
        tolerance = 1e-10*np.maximum(1., scale**2)
        return ~((x > 0) & (delta > tolerance) & (poly > tolerance*scale**2))

    def query_fits(self, anchors, max_backbone_rmsd, *, attachment_limits=None, **kwargs):
        """Return exact fits; identity/exclusion/budget validation stays native.

        Each fit is (record, rmsd, rotation, translation). Source coordinates
        transform as mobile @ rotation + translation, exactly as the original
        pair geometry owner. Bounded chunks limit working memory, never results.
        """
        anchors = self._query_input(anchors, max_backbone_rmsd)
        ids, counts = self._candidate_ids(anchors, max_backbone_rmsd, **kwargs)
        start = time.monotonic()
        target_center = anchors.mean(axis=0)
        tc = anchors-target_center
        fits = []
        backbone_accepted = svd_count = 0
        for offset in range(0, len(ids), 65536):
            batch = ids[offset:offset+65536]
            xc = self.centered[batch]
            covariance = np.einsum('nki,kj->nij', xc, tc)
            if len(batch) >= 128:
                possible = self._rotation_possible(xc, tc, covariance, max_backbone_rmsd)
                batch, xc, covariance = batch[possible], xc[possible], covariance[possible]
            if not len(batch):
                continue
            svd_count += len(batch)
            u, _, vt = np.linalg.svd(covariance)
            d = np.ones((len(batch), 3))
            d[:, 2] = np.linalg.det(u @ vt)
            rotations = (u*d[:, None, :]) @ vt
            rmsds = np.sqrt(np.mean(np.sum((xc @ rotations-tc)**2, axis=2), axis=1))
            good = np.flatnonzero(rmsds <= max_backbone_rmsd)
            backbone_accepted += len(good)
            if attachment_limits is not None and len(good):
                translations = target_center-np.einsum('ni,nij->nj', self.centers[batch[good]], rotations[good])
                good = good[self._attachment_mask(batch[good], rotations[good], translations,
                                                  anchors, attachment_limits)]
            for k in good:
                record_id = batch[k]
                rotation = rotations[k]
                translation = target_center-self.centers[record_id] @ rotation
                fits.append((self.records[record_id], float(rmsds[k]), rotation, translation))
        counts.update(distance_candidates=len(ids), backbone_fits=len(ids),
                      rejected_backbone=len(ids)-backbone_accepted,
                      index_svd_count=svd_count, index_rotation_bound_rejected=len(ids)-svd_count,
                      index_attachment_rejected=backbone_accepted-len(fits),
                      index_attachment_candidates=len(fits),
                      index_fit_seconds=time.monotonic()-start)
        return {'fits': fits, 'counts': counts}


class TargetedPairIndex:
    """Parent-bound target masks; at most 128 sparse masks and 192 MiB retained.

    A repairing polar atom belongs to one template endpoint. Its three own
    backbone errors already obey sum(error**2) <= 6*e**2. Testing just these
    three anchors is therefore necessary for the existing six-anchor bound.
    Role assignment reversal pairs adjacent records, so the same site mask
    serves the second endpoint by addressing record_id XOR 1. The final
    six-anchor target predicate and exact Kabsch fit retain authority.
    """
    def __init__(self, index, target_atoms, removal_targets):
        self.index = index
        self.records = index.records
        self.target_atoms = copy.deepcopy(target_atoms)
        self.removal_targets = frozenset(removal_targets)
        self._site_masks = OrderedDict()
        self._mask_bytes = 0
        self._owner_atoms = None
        self._mask_lock = threading.RLock()

    def _site_mask(self, anchors, max_backbone_rmsd):
        key = (float(max_backbone_rmsd), np.asarray(anchors, dtype=float).tobytes())
        with self._mask_lock:
            if key in self._site_masks:
                self._site_masks.move_to_end(key)
                return self._site_masks[key], False
            # Cache each reachable (record, polar atom) for each target. Only
            # the owner side is needed: reversing an assignment is id XOR 1.
            index = self.index
            flat_dtype = np.min_scalar_type(index.polar_roles.size)
            threshold = 6*max_backbone_rmsd**2
            threshold += 1e-6*max(1., threshold)
            if self._owner_atoms is None:
                owner = (index.polar_endpoints == 0) & (index.polar_roles != 0)
                slots = np.flatnonzero(owner).astype(flat_dtype)
                roles = index.polar_roles.ravel()[slots]
                features = index.polar_distances.reshape(-1, 6)[slots, :3]
                self._owner_atoms = slots, roles, features
            slots, roles, features = self._owner_atoms
            masks = []
            # A single CA radial error already bounds the full residual
            # from below. Avoid constructing any (atom,3) arrays for distant
            # targets. Only complete three- and six-anchor tests decide.
            radius = 3.5+math.sqrt(threshold)
            for target in self.target_atoms:
                distance = np.linalg.norm(anchors[1]-target['coordinates'])
                possible = np.abs(features[:, 1]-distance) <= radius
                possible &= (roles & _partner_roles(target)) != 0
                rows = np.flatnonzero(possible)
                valid = _radial_possible(features[rows], anchors, target, threshold)
                masks.append(slots[rows[valid]])
            self._site_masks[key] = masks
            self._mask_bytes += sum(m.nbytes for m in masks)
            while len(self._site_masks) > 128 or self._mask_bytes > 192*1024**2:
                _, removed = self._site_masks.popitem(last=False)
                self._mask_bytes -= sum(m.nbytes for m in removed)
            return masks, True

    def _endpoint_prefilter(self, anchors, max_backbone_rmsd, ids, mutable_endpoints):
        if len(mutable_endpoints) != 2:
            raise ValueError('mutable_endpoints must contain two booleans')
        start = time.monotonic()
        counts = dict(index_endpoint_mask_builds=0, index_endpoint_mask_hits=0)
        # Whole-library mask preparation cannot amortize a tiny candidate list.
        # This selects an execution strategy only, never a candidate quota.
        if len(ids) < min(8192, max(1, len(self.records)//8)):
            counts.update(index_endpoint_candidates=len(ids), index_endpoint_seconds=0.)
            filtered = self.index._target_ids(ids, anchors, max_backbone_rmsd,
                                              self.target_atoms, mutable_endpoints)
            counts['index_full_target_seconds'] = time.monotonic()-start
            return filtered, counts
        active = np.zeros(len(self.records), dtype=bool)
        active[ids] = True
        masks = []
        for endpoint, mutable in enumerate(mutable_endpoints):
            if mutable:
                mask, built = self._site_mask(anchors[3*endpoint:3*endpoint+3], max_backbone_rmsd)
                counts['index_endpoint_mask_builds' if built else 'index_endpoint_mask_hits'] += 1
                masks.append((endpoint, mask))
        counts['index_endpoint_seconds'] = time.monotonic()-start
        start = time.monotonic()
        width = self.index.polar_roles.shape[1]
        reachable = np.zeros(len(self.records), dtype=bool)
        passed = np.zeros(len(self.records), dtype=bool)
        for endpoint, mask in masks:
            for target, slots in zip(self.target_atoms, mask):
                if not len(slots):
                    continue
                records = (slots // width) ^ endpoint
                take = active[records]
                rid = records[take]
                reachable[rid] = True
                features = self.index.polar_distances[rid, slots[take] % width]
                valid = _radial_possible(features, anchors, target, 6*max_backbone_rmsd**2+1e-7)
                passed[rid[valid]] = True
                active[rid[valid]] = False
        counts.update(index_endpoint_candidates=int(reachable.sum()), index_full_target_seconds=time.monotonic()-start)
        return ids[passed[ids]], counts

    def query(self, anchors, max_backbone_rmsd, **kwargs):
        return self.index.query(anchors, max_backbone_rmsd, target_atoms=self.target_atoms,
            removal_targets=self.removal_targets, _target_prefilter=self._endpoint_prefilter, **kwargs)

    def query_fits(self, anchors, max_backbone_rmsd, **kwargs):
        return self.index.query_fits(anchors, max_backbone_rmsd, target_atoms=self.target_atoms,
            removal_targets=self.removal_targets, _target_prefilter=self._endpoint_prefilter, **kwargs)


INDEX_VERSION = 'pair-six-anchor-v2'
_INDEX_ARRAYS = ('anchors', 'centers', 'centered', 'identities', 'descriptors',
                 'polar_distances', 'polar_roles', 'polar_endpoints',
                 'cb_coordinates', 'cb_lengths', 'cb_angles')


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _source_identity(path):
    before = path.stat()
    digest = _file_sha256(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('pair library changed while computing its source identity')
    return dict(path=str(path), size=after.st_size, mtime_ns=after.st_mtime_ns,
                sha256=digest, index_version=INDEX_VERSION)


def _cache_read(directory, identity):
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest.get('source') != identity:
        raise ValueError(f'pair index source identity mismatch: {directory}')
    for name, digest in manifest['files'].items():
        if Path(name).name != name or _file_sha256(directory/name) != digest:
            raise ValueError(f'pair index cache is incomplete or corrupt: {directory}; remove this cache entry and rebuild')
    payload = json.loads((directory/'snapshot.json').read_bytes())
    snapshot = (dict(payload['pairs']), payload['sha256'], payload['library_pairs'], payload['families'])
    if snapshot[1] != identity['sha256']:
        raise ValueError(f'pair index cached library digest mismatch: {directory}')
    index = object.__new__(PairDistanceIndex)
    for name in _INDEX_ARRAYS:
        setattr(index, name, np.load(directory/(name+'.npy'), mmap_mode='r', allow_pickle=False))
    index.records = []
    for i, (pair_id, roles, edges) in enumerate(payload['records']):
        roles = tuple(roles)
        edges = [tuple(edge) for edge in edges]
        index.records.append((pair_id, roles, index.anchors[2*i], edges))
        index.records.append((pair_id, roles[::-1], index.anchors[2*i+1], edges))
    index.tree = cKDTree(index.descriptors)
    index.build_seconds = manifest['build_seconds']
    index.source_identity = identity
    index.cache_origin = 'disk_hit'
    return snapshot, index


def _cache_write(directory, identity, snapshot, index):
    directory.mkdir(parents=True, exist_ok=True)
    # Publish the verified manifest last. A partial uncommitted cache is reusable
    # only after a complete rebuild; it never stands in for validated source.
    with tempfile.TemporaryDirectory(prefix='.building-', dir=directory.parent) as temporary:
        temporary = Path(temporary)
        for name in _INDEX_ARRAYS:
            np.save(temporary/(name+'.npy'), getattr(index, name), allow_pickle=False)
        payload = dict(pairs=list(snapshot[0].items()), sha256=snapshot[1],
                       library_pairs=snapshot[2], families=snapshot[3],
                       records=[(r[0], r[1], r[3]) for r in index.records[::2]])
        with open(temporary/'snapshot.json', 'w') as stream:
            json.dump(payload, stream, separators=(',', ':'), allow_nan=False)
        names = [name+'.npy' for name in _INDEX_ARRAYS]+['snapshot.json']
        manifest = dict(source=identity, build_seconds=index.build_seconds,
                        files={name: _file_sha256(temporary/name) for name in names})
        (temporary/'manifest.json').write_text(json.dumps(manifest, sort_keys=True))
        for name in names+['manifest.json']:
            os.replace(temporary/name, directory/name)


@lru_cache(maxsize=1)
def _load_pair_index(path, size, mtime_ns, source_sha256, index_cache, implementation):
    identity = dict(path=path, size=size, mtime_ns=mtime_ns, sha256=source_sha256,
                    index_version=INDEX_VERSION, implementation=implementation)
    directory = None
    if index_cache is not None:
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = Path(index_cache)/key
        if (directory/'manifest.json').is_file():
            return _cache_read(directory, identity)
    snapshot = geometry._selected_library(path, {'pair_types': 'all'})
    stat = Path(path).stat()
    if snapshot[1] != source_sha256 or (stat.st_size, stat.st_mtime_ns) != (size, mtime_ns):
        raise ValueError('pair library changed during strict source validation')
    index = PairDistanceIndex(snapshot[0])
    index.source_identity = identity
    index.cache_origin = 'validated_source'
    if directory is not None:
        _cache_write(directory, identity, snapshot, index)
    return snapshot, index


def pair_index(path, index_cache=None):
    """Load a verified library; disk reuse is opt-in at an explicit caller path.

    Content is hashed even on in-process hits: changing bytes while restoring
    size/mtime cannot reuse a stale library. Cache arrays are data-only NumPy
    files; no executable pickle or library-directory writes are involved.
    """
    started = time.monotonic()
    path = Path(path).resolve()
    identity = _source_identity(path)
    implementation = hashlib.sha256(Path(__file__).read_bytes()+Path(geometry.__file__).read_bytes()).hexdigest()
    cache = None if index_cache is None else str(Path(index_cache).resolve())
    snapshot, index = _load_pair_index(str(path), identity['size'], identity['mtime_ns'],
                                      identity['sha256'], cache, implementation)
    return snapshot, index, time.monotonic()-started


def pair_repair_options(*, structure_path, binder_chain, binder_sequence, mutable_positions,
                        library_path, sites, max_candidates=None, clash_checker=None, placement_filter=None,
                        target_atoms=None, removal_targets=(), index_cache=None, scan_workers=None):
    if max_candidates is not None and (type(max_candidates) is not int or max_candidates < 1):
        raise ValueError('max_candidates must be None or a positive integer')
    parameters = {'pair_types': 'all'}
    if scan_workers is not None:
        parameters['scan_workers'] = scan_workers
    snapshot,index,load_seconds = pair_index(library_path, index_cache=index_cache)
    source_identity = index.source_identity
    cache_origin = index.cache_origin
    if target_atoms is not None:
        index=TargetedPairIndex(index,target_atoms,set(removal_targets))
    cap = max_candidates if max_candidates is not None else 2**63-1
    search = geometry._pair_candidate_search(1,cap,2**63-1)
    final = geometry._search_pair_geometry(structure_path=structure_path,binder_chain=binder_chain,
        binder_sequence=binder_sequence,mutable_positions=mutable_positions,library_path=library_path,
        reference_sequence=binder_sequence,max_total_mutations=2,max_edits=2,sites=sites,
        parameters=parameters,_pair_set=search,
        _library_snapshot=snapshot,_candidate_record_index=index,_clash_checker=clash_checker,
        _placement_filter=placement_filter)
    return dict(options=search['options'],search_exhausted=search['search_exhausted'],
        statistics=final['metadata']['statistics'],static_index_load_seconds=load_seconds,
        library_sha256=snapshot[1],library_pairs=snapshot[2],
        index_source=source_identity, index_cache_origin=cache_origin,
        index_bound='cross-anchor box and energy bounds; exact six-anchor RMSD')
