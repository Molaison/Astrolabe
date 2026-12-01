from astrolabe.mutators.ligandmpnn import LigandMPNNMutator


class SurfProMutator(LigandMPNNMutator):
    """Structure-conditioned mutator backed by JocelynSong/SurfPro."""

    name = "SurfPro"
    proposal_decode_kind = "greedy_surface_autoregression"
    capabilities = LigandMPNNMutator.capabilities

    def shutdown(self) -> None:
        self.runner.close()
