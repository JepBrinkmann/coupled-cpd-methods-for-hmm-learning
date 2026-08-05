"""Coupling blocks for coupled JPT solvers.

Each block writes ``state.T`` / ``state.pi`` (and may permute ``state.A``,
``state.O``, ``state.C`` for cross-channel alignment). See ``protocol.py``
for the shared ``CouplingBlock`` protocol and helper utilities.
"""

from hmm_lib.solvers.coupled.coupling.combined_form2 import CombinedForm2Coupling
from hmm_lib.solvers.coupled.coupling.consensus import ConsensusCoupling
from hmm_lib.solvers.coupled.coupling.em_bridge import EMBridgeCoupling
from hmm_lib.solvers.coupled.coupling.manifold_pg import ManifoldPGCoupling
from hmm_lib.solvers.coupled.coupling.perm_joint import PermJointCoupling
from hmm_lib.solvers.coupled.coupling.protocol import CouplingBlock, FitBlock
from hmm_lib.solvers.coupled.coupling.soft_perm import SoftPermCoupling
from hmm_lib.solvers.coupled.coupling.soft_probe import SoftProbeCoupling
from hmm_lib.solvers.coupled.coupling.stacked_mirror import StackedMirrorCoupling
from hmm_lib.solvers.coupled.coupling.stacked_nnls import StackedNNLSCoupling
from hmm_lib.solvers.coupled.coupling.stacked_pinv import StackedPinvCoupling
from hmm_lib.solvers.coupled.coupling.struct_T import StructTCoupling

__all__ = [
    "CouplingBlock",
    "FitBlock",
    "SoftProbeCoupling",
    "StackedNNLSCoupling",
    "StackedPinvCoupling",
    "StackedMirrorCoupling",
    "ManifoldPGCoupling",
    "CombinedForm2Coupling",
    "ConsensusCoupling",
    "SoftPermCoupling",
    "StructTCoupling",
    "EMBridgeCoupling",
    "PermJointCoupling",
]
