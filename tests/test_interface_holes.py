from types import SimpleNamespace
import math
import pytest
from astrolabe.losses.interface_holes import interface_residues, native_interface_holes


class Pose:
    def __init__(self, coords, chains):
        self.coords, self.chains = coords, chains
    def total_residue(self): return len(self.coords)
    def pdb_info(self): return SimpleNamespace(chain=lambda i:self.chains[i-1])
    def residue(self, i):
        return SimpleNamespace(is_protein=lambda:True, nheavyatoms=lambda:1,
                               xyz=lambda j:SimpleNamespace(x=self.coords[i-1][0],y=0.,z=0.))


@pytest.mark.parametrize('a,b,d', [(['A'],['A'],10),(['A'],['C'],10),(['A'],['B'],0),(['A'],['B'],float('nan'))])
def test_invalid_groups_or_distance(a,b,d):
    with pytest.raises(ValueError): interface_residues(Pose([[0],[5]],['A','B']),a,b,d)


def test_empty_interface_and_nonfinite_coordinates():
    with pytest.raises(ValueError): interface_residues(Pose([[0],[20]],['A','B']),['A'],['B'],10)
    with pytest.raises(ValueError): interface_residues(Pose([[0],[math.nan]],['A','B']),['A'],['B'],10)


def test_real_native_score_is_one_complete_pose_call(monkeypatch):
    import pyrosetta
    from pyrosetta.rosetta.protocols import simple_filters
    pose = Pose([[0],[30],[5],[100]], ['A','A','B','B'])
    calls=[]
    class FakeFilter:
        def set_residue_selector(self,s): calls.append('selector')
        def report_sm(self,p):
            assert p is pose
            calls.append('report')
            return -0.5
    monkeypatch.setattr(simple_filters,'HolesFilter',FakeFilter)
    value, selected = native_interface_holes(pose,['A'],['B'],10)
    assert value==-0.5 and selected==[1,3] and calls==['selector','report']
