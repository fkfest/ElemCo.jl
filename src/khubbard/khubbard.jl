"""
    KHubbard

Transcorrelated coupled cluster for the momentum-space Hubbard model with the full three-body part of the
similarity-transformed Hamiltonian ``H̄ = e^{-τ} H e^{τ}``, ``τ = J Σ_i n_{i↑} n_{i↓}``:
- TC-CCD by Newton–Krylov, and TC-DCD (`method=:dcd`, as Molpro's `ugjkdcd` with SPINADAPT=2),
- their Λ equations,
- the perturbative triples correction (T)_Λ (TC-CCD(T)_Λ, TC-DCD(T)_Λ with the unmodified triples feedback).

The equations are the spin-orbital terms generated with Wick's theorem by `tcwick.py` and `kcc_tc.py` (Molpro
repository, utilities/hubbard), written to `tc_ccd_terms.txt` by `export_tc_terms.py`. Here they are
1. expanded in spin,
2. reduced to the canonical spin blocks of a closed-shell singlet (T2: αα, αβ; T3: ααα, ααβ),
3. grouped into skeletons (terms with the same amplitude network).

Every factor of the TC Hubbard Hamiltonian is a short sum of products of one-leg functions of the momenta, times
momentum conservation. In each term, conservation at the Hamiltonian vertex follows from that of the output. So the
amplitudes are summed over their Hamiltonian legs independently (weighted marginals), and a term is a product of
marginals on the momentum-conserving output entries. No contraction over the three-body legs is needed.

The triples correction never stores T3: E3 and the feedback ``1/4 ℓ⋅dR_2`` are linear in T3, so they are
``T_3⋅L_3`` with left triples vectors from the generated gradients with respect to T3. T3 and the left vectors are
built slice by slice (positions of one virtual index), each group of skeletons as one GEMM per conserved momentum
(see `t3eval.jl`). The Newton and Λ solvers work in the space of physical amplitudes (antisymmetric, spin-flip
symmetric), where the Jacobian has no null space.

```julia
lat = KHubbard.KLattice((3, 4))
tc = KHubbard.TCHubbardCC(lat, 10, 4.0, -0.541472321406328)
t2, info = KHubbard.solve_tcccd(tc)
l2, linfo = KHubbard.solve_lambda(tc, t2)
res = KHubbard.tc_triples(tc, t2, l2)      # E3, dE_Lambda, dE_T2
```
"""
module KHubbard
using LinearAlgebra
using Printf

export KLattice, TCHubbardCC, tc_energy, tc_residual, tc_jacobian, tc_jacobian_t, tc_lambda_rhs
export solve_tcccd, solve_lambda, tc_triples

include("klattice.jl")
include("momtensors.jl")
include("tcterms.jl")
include("tceval.jl")
include("t3eval.jl")
include("tcccd.jl")

end
