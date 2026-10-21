"""
    tc_jopt(lat, nelec, U)

Optimal Gutzwiller parameter ``J`` of the closed-shell RHF determinant (`nelec/2` lowest orbitals per spin), as in
Dobrautz, Luo, Alavi, PRB 99, 075119 (2019), appendix A, Molpro's HUBBARD_JOPT and `hubbard_jopt.py` of the Molpro
repository: the projection of ``(H̄(J) - E)|Φ⟩ = 0`` onto ``τ|Φ⟩``, ``⟨Φ|(τ - ⟨τ⟩)^† H̄(J)|Φ⟩ = 0``, i.e. the sum
of all opposite-spin double-excitation elements ``⟨Φ_{iα jβ}^{aα bβ}|H̄(J)|Φ⟩`` (the αβ doubles residual at
``T_2 = 0``) vanishes. With sums over the occupied ``p, q`` and the virtual ``a`` (``b = p + q - a`` virtual)
```math
f(J) = \\frac{U}{2} s_0 + (e^J - 1) s_a + (e^{-J} - 1) s_p + \\frac{2(\\cosh J - 1)}{M} s_3 ,
```
``s_0 = Σ 1``, ``s_a = Σ ε_a``, ``s_p = Σ ε_p``,
``s_3 = Σ [-N_{occ} (ε_p + ε_a) + Σ_{s ∈ occ} (ε(p+q-s) + ε(a-q+s))]``.
``f`` is quadratic in ``e^J``; the root is the one next to ``J = 0`` in the direction in which ``f(0)`` points
(``J < 0`` for ``U > 0``), which is the root the bracketing search of `hubbard_jopt.py` finds. Any hopping, twist and
cell.
"""
function tc_jopt(lat::KLattice, nelec::Integer, U::Real)
  s0, sa, sp, s3 = jopt_sums(lat, nelec)
  f0 = 0.5U * s0
  (s0 == 0 || f0 == 0) && return 0.0
  M = lat.M
  # f(J) = c0 + cp e^J + cm e^-J, i.e. cp x^2 + c0 x + cm = 0 with x = e^J
  cp, cm = sa + s3 / M, sp + s3 / M
  c0 = f0 - sa - sp - 2s3 / M
  js = [log(x) for x in quadratic_roots(cp, c0, cm) if x > 0]
  side = filter(j -> f0 > 0 ? j < 0 : j > 0, js)
  isempty(side) && error("no optimal J on the side of the sign of f(0)")
  return f0 > 0 ? maximum(side) : minimum(side)
end

"""
    jopt_function(lat, nelec, U, J)

``f(J)`` of [`tc_jopt`](@ref); ``2 f(J)/M`` is the sum of the αβ doubles residual at ``T_2 = 0``.
"""
function jopt_function(lat::KLattice, nelec::Integer, U::Real, J::Real)
  s0, sa, sp, s3 = jopt_sums(lat, nelec)
  return 0.5U * s0 + (exp(J) - 1) * sa + (exp(-J) - 1) * sp + 2(cosh(J) - 1) / lat.M * s3
end

""" the J-independent sums ``s_0, s_a, s_p, s_3`` of [`tc_jopt`](@ref) (one spin) """
function jopt_sums(lat::KLattice, nelec::Integer)
  n, M = closed_shell_nocc(lat, nelec), lat.M
  e, add, neg = lat.eps, lat.add, lat.neg
  occ = 1:n
  isocc = [p <= n for p in 1:M]
  X = [sum((e[add[k, neg[s]]] for s in occ); init=0.0) for k in 1:M]   # Σ_s ε(k - s)
  Y = [sum((e[add[k, s]] for s in occ); init=0.0) for k in 1:M]        # Σ_s ε(k + s)
  s0, sa, sp, s3 = 0, 0.0, 0.0, 0.0
  for p in occ, q in occ
    pq = add[p, q]
    for a in n+1:M
      isocc[add[pq, neg[a]]] && continue
      s0 += 1
      sa += e[a]
      sp += e[p]
      s3 += -n * (e[p] + e[a]) + X[pq] + Y[add[a, neg[q]]]
    end
  end
  return s0, sa, sp, s3
end

""" real roots of ``a x^2 + b x + c`` (numerically stable form) """
function quadratic_roots(a, b, c)
  a == 0 && return b == 0 ? Float64[] : [-c / b]
  disc = b^2 - 4a * c
  disc < 0 && return Float64[]
  q = -0.5 * (b + copysign(sqrt(disc), b))
  return q == 0 ? [0.0] : [q / a, c / q]
end

"""
    tc_reference_energy(lat, nelec, U, J)

``⟨Φ|H̄(J)|Φ⟩`` of the closed-shell RHF determinant (as `hubbard_jopt.py`; equal to `TCHubbardCC(...).eref`):
```math
E = 2 Σ_p ε_p + \\frac{U n^2 + 2 c\\, n Σ_p ε_p}{M} - \\frac{2c}{M^2} \\Big[n^2 Σ_p ε_p - Σ_{p,q,s} ε(p+s-q)\\Big],
```
``c = 2(\\cosh J - 1)``, ``n = N/2``, all sums over the occupied orbitals.
"""
function tc_reference_energy(lat::KLattice, nelec::Integer, U::Real, J::Real)
  n, M = closed_shell_nocc(lat, nelec), lat.M
  e, add, neg = lat.eps, lat.add, lat.neg
  occ = 1:n
  c = 2 * (cosh(J) - 1)
  se = sum(e[occ]; init=0.0)
  conv = 0.0
  for p in occ, s in occ
    ps = add[p, s]
    for q in occ
      conv += e[add[ps, neg[q]]]
    end
  end
  return 2se + (U * n^2 + 2c * n * se) / M - 2c * (n^2 * se - conv) / M^2
end

""" number of doubly occupied orbitals of the closed-shell RHF determinant with `nelec` electrons (error otherwise) """
function closed_shell_nocc(lat::KLattice, nelec::Integer)
  (iseven(nelec) && 0 <= nelec <= 2lat.M) || error("closed shell needed: $nelec electrons on $(lat.M) sites")
  n = nelec ÷ 2
  if 0 < n < lat.M && lat.eps[n+1] - lat.eps[n] < 1e-9
    error("open shell: $nelec electrons, closed shells $(closed_shells(lat))")
  end
  return n
end
