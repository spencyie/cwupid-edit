"""Optional staged all-kind mask search using the reserved v2 allocation."""
from .solver_v2 import AllocationSearch


VERSION='joint-target-fit/20261023-v3-source-topologies'


class TopologySearch(AllocationSearch):
    version=VERSION

    def _coarse(self):
        # Source topology and quad seeds receive initial literal evaluations.
        # Only the current best can promote one of them to a coarse branch;
        # fourteen topology alternatives never become fourteen equal starts.
        initial_only=getattr(self.space,'initial_only_seed_programs',set())
        saved=self._seeds
        try:
            self._seeds=[row for row in saved if not any(
                row.get('phase') in {'seeds/literal/'+name,'seeds/encoded/'+name}
                for name in initial_only)]
            return super()._coarse()
        finally:self._seeds=saved
