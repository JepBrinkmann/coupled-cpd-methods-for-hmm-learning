"""Fit blocks for coupled JPT solvers — write A, O, C given fixed T, pi."""

from hmm_lib.solvers.coupled.fit.cpd_als import CPDAlsFit
from hmm_lib.solvers.coupled.fit.cpd_als_delay import CPDAlsDelayFit
from hmm_lib.solvers.coupled.fit.cpd_als_extrap import CPDAlsExtrapFit
from hmm_lib.solvers.coupled.fit.cpd_cyclic import CPDCyclicFit
from hmm_lib.solvers.coupled.fit.bcd import BCDFit
from hmm_lib.solvers.coupled.fit.form2_mm import Form2MMFit
from hmm_lib.solvers.coupled.fit.hybrid import HybridFit
from hmm_lib.solvers.coupled.fit.joint import JointFit
from hmm_lib.solvers.coupled.fit.moment_em import MomentEMFit
from hmm_lib.solvers.coupled.fit.sync_cpd import SyncCPDFit

__all__ = [
    "CPDAlsFit",
    "CPDAlsDelayFit",
    "CPDAlsExtrapFit",
    "CPDCyclicFit",
    "BCDFit",
    "Form2MMFit",
    "HybridFit",
    "JointFit",
    "MomentEMFit",
    "SyncCPDFit",
]
