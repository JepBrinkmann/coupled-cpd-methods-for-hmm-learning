from hmm_lib.utils.metrics import (
    FitResult,
    hmm_error,
    jpt_error,
    frob_rel,
    frob_abs,
    spectral_gap,
    mixing_time,
    effective_sample_size,
    jpt_error_bound_expected,
    jpt_error_bound_highprob,
    required_samples,
    emission_overlap,
    summary_stats,
)
from hmm_lib.utils.linalg import (
    proj_col_stochastic,
    proj_simplex,
    proj_col_simplex,
    khatri_rao,
    als_update,
    cpd_reconstruct,
    cpd_loss,
    recover_T_from_BC,
    build_A_from_OTpi,
)
from hmm_lib.utils.permutation import (
    # Brute force
    find_best_permutation_transition_brute,
    find_best_permutation_joint_emission_brute,
    find_best_permutation_brute,          # alias
    find_best_permutation_hungarian,
    # Apply
    perm_to_matrix,
    apply_perm_to_params,
    apply_permutation,
    apply_permutation_to_O,
    # Internal / cross-channel alignment (CoupledCPD / StructuredHardCoupled)
    align_channels_by_transition,
    align_channels_by_pi,
    align_all_channels,                   # alias
    reconcile_uncoupled_channels,
    # Hard-coupled alignment (no per-channel T)
    align_channels_by_C,
    align_T_to_O_consensus,
    align_T_to_O0,                        # alias
    # Ground-truth comparison
    find_canonical_permutation_across_channels,
    align_fit_result,
    align_fit_result_to_ground_truth,
)
from hmm_lib.utils.bounds import (
    BoundComponents,
    compute_bound,
    efficiency_ratio,
    compare_to_bound,
    bound_vs_parameter,
    calibrate_constant,
    print_bound_table,
    emission_overlap_metric,
    emission_overlap_matrix,
    overlap_norm_metric,
    factor_jpt_noise,
    factor_channel_gain,
    factor_emission_conditioning,
    factor_mixing,
)