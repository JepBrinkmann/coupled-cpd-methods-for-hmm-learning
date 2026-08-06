# References

Bibliography from the thesis paper
([local PDF](A%20Novel%20Hidden%20Markov%20Model%20Learning%20Method%20Using%20Coupled%20Canonical%20Polyadic%20Decomposition.pdf)),
plus anchors used by the rest of these docs. Cite as
`([Author, year](references.md#ref-…))` from a sibling folder, or
`([Author, year](../references.md#ref-…))` from `theory/`, `math/`, etc.

---

1. <a id="ref-baggenstoss2001"></a>
   P. M. Baggenstoss, “A modified Baum–Welch algorithm for hidden Markov
   models with multiple observation spaces,” *IEEE Transactions on Speech
   and Audio Processing*, vol. 9, no. 4, pp. 411–416, 2001.

2. <a id="ref-kuznetsov2019"></a>
   M. A. Kuznetsov and I. V. Oseledets, “Tensor train spectral method for
   learning of hidden Markov models (HMM),” *Computational Methods in
   Applied Mathematics*, vol. 19, no. 1, pp. 93–99, 2019.

3. <a id="ref-huang2018"></a>
   K. Huang, X. Fu, and N. Sidiropoulos, “Learning hidden Markov models
   from pairwise co-occurrences with application to topic modeling,” in
   *International Conference on Machine Learning*, pp. 2068–2077, PMLR,
   2018.

4. <a id="ref-skau2024"></a>
   E. Skau, A. Hollis, S. Eidenbenz, K. Rasmussen, and B. Alexandrov,
   “Generating hidden Markov models from process models through
   nonnegative tensor factorization,” *ACM Transactions on Modeling and
   Computer Simulation*, vol. 34, no. 4, pp. 1–19, 2024.

5. <a id="ref-anandkumar2014"></a>
   A. Anandkumar, R. Ge, D. Hsu, S. M. Kakade, and M. Telgarsky,
   “Tensor decompositions for learning latent variable models,” *Journal
   of Machine Learning Research*, vol. 15, no. 1, pp. 2773–2832, 2014.

6. <a id="ref-anandkumar2012"></a>
   A. Anandkumar, D. Hsu, and S. M. Kakade, “A method of moments for
   mixture models and hidden Markov models,” in *Conference on Learning
   Theory*, pp. 33–1, JMLR Workshop and Conference Proceedings, 2012.

7. <a id="ref-kolda2009"></a>
   T. G. Kolda and B. W. Bader, “Tensor decompositions and applications,”
   *SIAM Review*, vol. 51, no. 3, pp. 455–500, 2009.

8. <a id="ref-norris1998"></a>
   J. R. Norris, *Markov Chains*. Cambridge University Press, 1998.

9. <a id="ref-cichocki2016"></a>
   A. Cichocki, N. Lee, I. Oseledets, A.-H. Phan, Q. Zhao, and
   D. P. Mandic, “Tensor networks for dimensionality reduction and
   large-scale optimization, part 1: Low-rank tensor decompositions,”
   *Foundations and Trends in Machine Learning*, vol. 9, no. 4–5,
   pp. 249–429, 2016.

10. <a id="ref-cichocki2017"></a>
    A. Cichocki, A.-H. Phan, Q. Zhao, N. Lee, I. Oseledets, M. Sugiyama,
    and D. Mandic, “Tensor networks for dimensionality reduction and
    large-scale optimizations, part 2: Applications and future
    perspectives,” *Foundations and Trends in Machine Learning*,
    vol. 9, no. 6, pp. 431–673, 2017.

11. <a id="ref-tran2016"></a>
    D. Tran, M. Kim, and F. Doshi-Velez, “Spectral M-estimation with
    applications to hidden Markov models,” in *Artificial Intelligence
    and Statistics*, pp. 1421–1430, PMLR, 2016.

12. <a id="ref-brinkmann2025"></a>
    J. Brinkmann, K. Batselier, and B. Hunyadi, “A novel multivariate
    hidden Markov model learning method using coupled canonical polyadic
    decomposition,” Master’s thesis, TU Delft, 2025.
    [TU Delft resolver](https://resolver.tudelft.nl/uuid:1637d43a-389e-41c4-ac09-779f8d57ca33).
    Local copy:
    [`docs/A Novel Hidden Markov Model Learning Method Using Coupled Canonical Polyadic Decomposition.pdf`](A%20Novel%20Hidden%20Markov%20Model%20Learning%20Method%20Using%20Coupled%20Canonical%20Polyadic%20Decomposition.pdf).
    *Errata / deviations.* Three places where the PDF and this library
    disagree:

    - **Stationary equation.** The PDF defines column-stochastic $T$ but
      occasionally writes $\pi^\top T=\pi^\top$; the correct stationary
      equation for that $T$ is $\pi=T\pi$ (see [HMM](theory/hmm.md)).
    - **Unweighted Form 2.** The PDF writes Form 2 as the unweighted
      $[\![A,B,C]\!]$. With $A$ storing the backward conditionals
      $P(Y_{t-1}\mid X_t)$, that tensor does not sum to $1$; the weighted
      form $[\![\lambda;A,B,C]\!]$ with $\lambda=T\pi$ — equivalently
      $\lambda=\pi$ under stationarity — is required. This library always
      reconstructs the weighted version (see [CPD](theory/cpd.md)).
    - **Soft-coupling blend.** The PDF applies structure as an
      **additive** pull with $\alpha=0.05$; this library uses a **convex
      blend** $\alpha\cdot\mathrm{ALS}+(1-\alpha)\cdot\mathrm{structure}$
      with $\alpha=0.95$ (`DEFAULT_COUPLED_ALPHA`). The two are nearly
      equivalent in effect once the column-stochastic projection $\psi$
      renormalises the result, since $\psi$ absorbs the overall scale
      difference; the reported knob values are inverses of each other.

13. <a id="ref-cheema2017"></a>
    S. A. Cheema, E. R. Balda, Y. Cheng, M. Haardt, A. Weiss, and
    A. Yeredor, “First-order perturbation analysis of the SECSI framework
    for the approximate CP decomposition of 3-D noise-corrupted low-rank
    tensors,” arXiv:1710.06693, 2017.

14. <a id="ref-tang2025"></a>
    R. Tang, J. Chhor, O. Klopp, and A. R. Zhang, “Revisit CP tensor
    decomposition: Statistical optimality and fast convergence,”
    arXiv:2505.23046, 2025.

15. <a id="ref-carr2020"></a>
    O. Carr, “Hidden Markov model toolbox for MATLAB,” 2020.
    <https://github.com/oliver-carr/Time-Varying-Hidden-Markov-Model>.

16. <a id="ref-kargas2021"></a>
    N. Kargas and N. D. Sidiropoulos, “Supervised learning and canonical
    decomposition of multivariate functions,” *IEEE Transactions on
    Signal Processing*, vol. 69, pp. 1097–1107, 2021.

---

## Additional (library / docs only)

17. <a id="ref-duchi2008"></a>
    J. Duchi, S. Shalev-Shwartz, Y. Singer, and T. Chandra, “Efficient
    projections onto the $`\ell_1`$-ball for learning in high dimensions,”
    in *ICML*, 2008. (Exact Euclidean simplex projection used in
    `proj_simplex`.)

18. <a id="ref-vogelstein2015"></a>
    J. T. Vogelstein, J. M. Conroy, V. Lyzinski, L. J. Podrazik,
    S. G. Kratzer, E. T. Harley, D. E. Fishkind, R. J. Vogelstein, and
    C. E. Priebe, “Fast approximate quadratic programming for graph
    matching,” *PLOS ONE*, vol. 10, no. 4, e0121002, 2015. (The FAQ
    algorithm behind `scipy.optimize.quadratic_assignment(method="faq")`,
    used by the `qap` transition-matching backend; see
    [permutation matching](solvers/permutation_matching.md).)

19. <a id="ref-umeyama1988"></a>
    S. Umeyama, “An eigendecomposition approach to weighted graph
    matching problems,” *IEEE Transactions on Pattern Analysis and
    Machine Intelligence*, vol. 10, no. 5, pp. 695–703, 1988. (Spectral
    eigenvector matching behind the `spectral` backend.)

20. <a id="ref-levin2009"></a>
    D. A. Levin, Y. Peres, and E. L. Wilmer, *Markov Chains and Mixing
    Times*. American Mathematical Society, 2009. (Spectral gap / mixing
    time and effective sample size used in
    `hmm_lib/utils/metrics/bounds.py`.)

21. <a id="ref-paulin2015"></a>
    D. Paulin, “Concentration inequalities for Markov chains by Marton
    couplings and spectral methods,” *Electronic Journal of
    Probability*, vol. 20, no. 79, pp. 1–32, 2015. (High-probability
    concentration bound used by `jpt_error_bound_highprob`.)
