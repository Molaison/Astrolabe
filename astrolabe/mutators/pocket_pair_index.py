"""Conservative nine-distance indexing of the existing natural pair search.

For a six-anchor RMSD cutoff e, each cross-anchor distance can change by at most
sqrt(12)*e (triangle inequality and Cauchy-Schwarz). The L-infinity range query
therefore cannot remove a pair that could satisfy the six-anchor RMSD cutoff.
No identity, rotamer, C_score or top-k heuristic enters this bound.
"""
from functools import lru_cache
from pathlib import Path
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from astrolabe.mutators import vdm_geometry as geometry


class PairDistanceIndex:
    def __init__(self, pairs):
        self.records = []
        self.descriptors = []
        self.identities=[]
        polar_distances=np.full((2*len(pairs),6,6),np.inf)
        polar_roles=np.zeros((2*len(pairs),6),dtype=np.uint8)
        for index, pair in pairs.items():
            edges = geometry._edges(pair)
            if not edges:
                continue
            first, second = geometry._library_roles(pair)
            for roles in ((first,second),(second,first)):
                anchors = np.array([pair[role]['backbone'][a] for role in roles for a in geometry.BACKBONE])
                record_number=len(self.records)
                feature=0
                for role in roles:
                    unit=pair[role]
                    donors=set(geometry.HYDROGEN_PARENT.get(unit['aa'],{}).values())
                    acceptors=set(geometry.ACCEPTORS.get(unit['aa'],()))
                    for name in sorted(donors|acceptors):
                        if name not in unit['sidechain']:
                            continue
                        polar_distances[record_number,feature]=np.linalg.norm(anchors-np.asarray(unit['sidechain'][name]),axis=1)
                        polar_roles[record_number,feature]=(1 if name in donors else 0)|(2 if name in acceptors else 0)
                        feature+=1
                self.identities.append([pair[role]['aa'] for role in roles])
                self.records.append((index,roles,anchors,edges))
                self.descriptors.append(self.descriptor(anchors))
        self.descriptors = np.asarray(self.descriptors, dtype=float).reshape(-1,9)
        self.tree = cKDTree(self.descriptors)
        self.identities=np.asarray(self.identities)
        self.polar_distances=polar_distances[:len(self.records)]
        self.polar_roles=polar_roles[:len(self.records)]

    @staticmethod
    def descriptor(anchors):
        anchors = np.asarray(anchors)
        return np.linalg.norm(anchors[:3,None,:]-anchors[None,3:,:],axis=-1).ravel()

    def query(self, anchors, max_backbone_rmsd, *, site_types=None, site_keys=None,
              target_atoms=None, removal_targets=None):
        ids=np.asarray(self.tree.query_ball_point(self.descriptor(anchors),math.sqrt(12)*max_backbone_rmsd+1e-8,p=np.inf),dtype=int)
        if not len(ids):
            return []
        if site_types is not None:
            keep=np.ones(len(ids),bool)
            for endpoint,allowed in enumerate(site_types):
                if allowed is not None:
                    keep &= np.isin(self.identities[ids,endpoint],allowed)
            ids=ids[keep]
        if target_atoms is not None and len(ids):
            needed=np.zeros(len(ids),bool)
            # Changing/repacking a target's own sidechain changes the obligation
            # itself; its old coordinate cannot safely define a distance filter.
            if removal_targets and site_keys and any(key in removal_targets for key in site_keys):
                needed[:]=True
            else:
                features=self.polar_distances[ids]
                roles=self.polar_roles[ids]
                threshold=6*max_backbone_rmsd**2+1e-7
                for target in target_atoms:
                    compatible=((roles&2)!=0) if 'donor' in target['roles'] else np.zeros_like(roles,dtype=bool)
                    if 'acceptor' in target['roles']:
                        compatible |= (roles&1)!=0
                    distances=np.linalg.norm(np.asarray(anchors)-target['coordinates'],axis=1)
                    residual=np.maximum(np.abs(features-distances)-3.5,0.)
                    allowed=compatible & (np.sum(residual*residual,axis=2)<=threshold)
                    if 'donor' in target['roles'] and 'acceptor' not in target['roles'] and target.get('hydrogens'):
                        hydrogen_allowed=np.zeros_like(allowed)
                        for hydrogen in target['hydrogens']:
                            hd=np.linalg.norm(np.asarray(anchors)-hydrogen,axis=1)
                            excess=np.maximum(np.abs(features-hd)-2.6,0.)
                            hydrogen_allowed |= np.sum(excess*excess,axis=2)<=threshold
                        allowed &= hydrogen_allowed
                    needed |= np.any(allowed,axis=1)
                ids=ids[needed]
        return [self.records[i] for i in sorted(ids)]


class TargetedPairIndex:
    def __init__(self,index,target_atoms,removal_targets):
        self.index=index
        self.records=index.records
        self.target_atoms=target_atoms
        self.removal_targets=removal_targets

    def query(self,anchors,max_backbone_rmsd,**kwargs):
        return self.index.query(anchors,max_backbone_rmsd,target_atoms=self.target_atoms,
            removal_targets=self.removal_targets,**kwargs)


@lru_cache(maxsize=1)
def _load_pair_index(path, size, mtime_ns):
    start = time.monotonic()
    snapshot = geometry._selected_library(path, {'pair_types':'all'})
    index = PairDistanceIndex(snapshot[0])
    return snapshot,index,time.monotonic()-start


def pair_index(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _load_pair_index(str(path),stat.st_size,stat.st_mtime_ns)


def pair_repair_options(*, structure_path, binder_chain, binder_sequence, mutable_positions,
                        library_path, sites, max_candidates=None, clash_checker=None, placement_filter=None,
                        target_atoms=None, removal_targets=()):
    if max_candidates is not None and (type(max_candidates) is not int or max_candidates < 1):
        raise ValueError('max_candidates must be None or a positive integer')
    snapshot,index,load_seconds = pair_index(library_path)
    if target_atoms is not None:
        index=TargetedPairIndex(index,target_atoms,set(removal_targets))
    cap = max_candidates if max_candidates is not None else 2**63-1
    search = geometry._pair_candidate_search(1,cap,2**63-1)
    final = geometry._search_pair_geometry(structure_path=structure_path,binder_chain=binder_chain,
        binder_sequence=binder_sequence,mutable_positions=mutable_positions,library_path=library_path,
        reference_sequence=binder_sequence,max_total_mutations=2,max_edits=2,sites=sites,
        parameters={'pair_types':'all'},_pair_set=search,
        _library_snapshot=snapshot,_candidate_record_index=index,_clash_checker=clash_checker,
        _placement_filter=placement_filter)
    return dict(options=search['options'],search_exhausted=search['search_exhausted'],
        statistics=final['metadata']['statistics'],static_index_load_seconds=load_seconds,
        library_sha256=snapshot[1],library_pairs=snapshot[2],
        index_bound='nine cross-anchor distances each within sqrt(12)*max_backbone_rmsd')
