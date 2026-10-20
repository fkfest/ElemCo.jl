# TC-CCD, Λ and TC-CCD(T)_Λ: setup, residuals, solvers.

"""
    TCHubbardCC(lat, nelec, U, J)

TC-CCD equations for the closed-shell RHF determinant of `nelec` electrons on lattice `lat` with on-site repulsion
`U` and correlation parameter `J` (``τ = J Σ_i n_{i↑} n_{i↓}``).

Contents: the evaluation plans of all kinds of terms, the Fock diagonal `f` (normal-ordered TC Fock operator, over
the orbitals), the reference energy `eref` and the doubles denominators `D2` (``f_i + f_j - f_a - f_b``).

Doubles are given as canonical blocks `[αα, αβ]` (arrays over i, j, a; b follows from momentum conservation).
"""
struct TCHubbardCC
  lat::KLattice
  nelec::Int
  U::Float64
  J::Float64
  sp::MomSpaces
  L2::MTLayout
  L3::MTLayout
  layouts::Dict{Symbol,MTLayout}
  wv::Dict{Tuple{Int,Char},Vector{Float64}}
  plans::Dict{Symbol,KindPlan}
  f::Vector{Float64}
  eref::Float64
  D2::Array{Float64,3}
end

function TCHubbardCC(lat::KLattice, nelec::Integer, U::Real, J::Real)
  (iseven(nelec) && 0 < nelec ÷ 2 <= lat.M) || error("closed shell needed: $nelec electrons on $(lat.M) sites")
  nocc = nelec ÷ 2
  if nocc < lat.M && lat.eps[nocc+1] - lat.eps[nocc] < 1e-9
    error("open shell: $nelec electrons, closed shells $(closed_shells(lat))")
  end
  sp = MomSpaces(lat, nocc)
  L2 = MTLayout(sp, "oovv", (-1, -1, 1, 1))
  L3 = MTLayout(sp, "ooovvv", (-1, -1, -1, 1, 1, 1))
  layouts = Dict(:t2 => L2, :d2 => L2, :l2 => L2, :t3 => L3)
  fun = one_leg_functions(lat)
  wv = Dict{Tuple{Int,Char},Vector{Float64}}()
  for s in ('o', 'v')
    wv[(0, s)] = ones(spacesize(sp, s))
    for (n, f) in enumerate(fun)
      wv[(n, s)] = f[sp.orbs[s]]
    end
  end
  a, b = exp(-J) - 1.0, exp(J) - 1.0
  pieces(sk) = skeleton_pieces(sk, fun, sp.orbs['o'], U, a, b, lat.M, lat.hops)
  plans = Dict{Symbol,KindPlan}()
  for (kind, sks) in tc_skeletons()
    spaces, dirs, nb = KIND_OUT[kind]
    plans[kind] = KindPlan(sks, MTLayout(sp, spaces, dirs), nb, layouts, wv, pieces)
  end
  none = Dict{Symbol,Any}()
  f = zeros(lat.M)
  f[sp.orbs['o']] .= -evaluate(plans[:fo], layouts, wv, none)[1]
  f[sp.orbs['v']] .= evaluate(plans[:fv], layouts, wv, none)[1]
  eref = evaluate(plans[:eref], layouts, wv, none)[1][]
  D2 = mt_from_func(sp, L2, o -> f[o[1]] + f[o[2]] - f[o[3]] - f[o[4]])
  return TCHubbardCC(lat, nelec, Float64(U), Float64(J), sp, L2, L3, layouts, wv, plans, f, eref, D2)
end

evaluate(tc::TCHubbardCC, kind::Symbol; amps...) = evaluate(tc.plans[kind], tc.layouts, tc.wv, Dict{Symbol,Any}(amps))

""" TC-CCD energy ``E_{ref} + ⟨Φ|(H̄ T_2)_c|Φ⟩`` """
tc_energy(tc::TCHubbardCC, t2) = tc.eref + evaluate(tc, :energy; t2)[1][]

""" doubles residual ``⟨D|(H̄ e^{T_2})_c|Φ⟩`` (canonical blocks) """
tc_residual(tc::TCHubbardCC, t2) = evaluate(tc, :r2; t2)

""" Jacobian of the residual applied to `d2` """
tc_jacobian(tc::TCHubbardCC, t2, d2) = evaluate(tc, :jd; t2, d2)

""" transposed Jacobian applied to the left vector `l2` (Lagrangian ``E + 1/4 Σ λ R``) """
tc_jacobian_t(tc::TCHubbardCC, t2, l2) = evaluate(tc, :gL; t2, l2)

""" right-hand side of the Λ equations, ``-∂E/∂T_2`` """
tc_lambda_rhs(tc::TCHubbardCC, t2) = [-x for x in evaluate(tc, :gE; t2)]

zero_doubles(tc::TCHubbardCC) = [zero(tc.D2), zero(tc.D2)]
_divide(x, d) = d == 0 ? 0.0 : x / d

""" first-order amplitudes ``R(0)/D_2`` """
first_order(tc::TCHubbardCC) = [_divide.(r, tc.D2) for r in tc_residual(tc, zero_doubles(tc))]

"""
    gmres(A, b, M; rtol, restart, maxcycles)

Restarted GMRES with right preconditioning for ``A x = b`` (`A`, `M ≈ A^{-1}` functions of vectors).
Returns the solution, the number of inner iterations and whether ``|b - A x| ≤ rtol |b|``.
"""
function gmres(A, b::Vector{Float64}, M; rtol=1e-10, restart=60, maxcycles=10)
  x = zeros(length(b))
  nb = norm(b)
  nb == 0 && return x, 0, true
  its = 0
  for cycle in 1:maxcycles
    r = cycle == 1 ? copy(b) : b - A(x)
    β = norm(r)
    β <= rtol * nb && return x, its, true
    V = [r ./ β]
    Z = Vector{Vector{Float64}}()
    H = zeros(restart + 1, restart)
    cs, sn = zeros(restart), zeros(restart)
    g = zeros(restart + 1)
    g[1] = β
    k = 0
    for j in 1:restart
      z = M(V[j])
      push!(Z, z)
      w = A(z)
      for i in 1:j
        H[i, j] = dot(V[i], w)
        w .-= H[i, j] .* V[i]
      end
      hn = norm(w)
      H[j+1, j] = hn
      for i in 1:j-1
        t = cs[i] * H[i, j] + sn[i] * H[i+1, j]
        H[i+1, j] = -sn[i] * H[i, j] + cs[i] * H[i+1, j]
        H[i, j] = t
      end
      ρ = hypot(H[j, j], H[j+1, j])
      cs[j], sn[j] = H[j, j] / ρ, H[j+1, j] / ρ
      H[j, j], H[j+1, j] = ρ, 0.0
      g[j+1] = -sn[j] * g[j]
      g[j] *= cs[j]
      its += 1
      k = j
      (abs(g[j+1]) <= rtol * nb || hn == 0) && break
      push!(V, w ./ hn)
    end
    y = UpperTriangular(H[1:k, 1:k]) \ g[1:k]
    for i in 1:k
      x .+= y[i] .* Z[i]
    end
  end
  return x, its, norm(b - A(x)) <= rtol * nb
end

function _preconditioner(tc::TCHubbardCC)
  d = vcat(vec(tc.D2), vec(tc.D2))
  nd = [x == 0 ? 1.0 : -x for x in d]
  return v -> v ./ nd
end

"""
    solve_tcccd(tc; t2=first_order(tc), tol=1e-10, maxit=30, verbose=true)

TC-CCD by Newton–Krylov (GMRES with the Fock denominators, step halving on the residual norm), as `solve` of
`kcc_tcm.py`. Returns the amplitudes and (iterations, residual, converged).
"""
function solve_tcccd(tc::TCHubbardCC; t2=nothing, tol=1e-10, maxit=30, verbose=true)
  t2 = t2 === nothing ? first_order(tc) : t2
  sh = size(tc.D2)
  prec = _preconditioner(tc)
  R = tc_residual(tc, t2)
  res = sqrt(blockdot(R, R))
  it, nkry = 0, 0
  t0 = time_ns()
  verbose && println("Iter       |R|          Energy            GMRES   Time")
  for outer it in 0:maxit-1
    res = sqrt(blockdot(R, R))
    verbose && @printf("%3i   %10.2e   %18.12f   %5i  %6.2f\n", it, res, tc_energy(tc, t2), nkry, (time_ns() - t0) / 1e9)
    res < tol && break
    Jop = let t = t2
      v -> scaledvec(tc_jacobian(tc, t, unscaledvec(v, sh)))
    end
    dx, nkry, _ = gmres(Jop, -scaledvec(R), prec; rtol=min(1e-3, 0.1 * res), restart=60, maxcycles=10)
    step = 1.0
    tn, Rn = t2, R
    while step > 1e-3
      tn = blocklin((1.0, t2), (step, unscaledvec(dx, sh)))
      Rn = tc_residual(tc, tn)
      sqrt(blockdot(Rn, Rn)) < res && break
      step /= 2
    end
    t2, R = tn, Rn
  end
  return t2, (iterations=it + 1, residual=res, converged=res < tol)
end

"""
    solve_lambda(tc, t2; rtol=1e-10, maxcycles=40)

Λ equations ``J^T λ = -∂E/∂T_2`` by GMRES (Fock-denominator preconditioner), as `solve_lambda` of `kcc_tcm.py`.
"""
function solve_lambda(tc::TCHubbardCC, t2; rtol=1e-10, maxcycles=40)
  sh = size(tc.D2)
  A(v) = scaledvec(tc_jacobian_t(tc, t2, unscaledvec(v, sh)))
  b = scaledvec(tc_lambda_rhs(tc, t2))
  x, its, conv = gmres(A, b, _preconditioner(tc); rtol, restart=60, maxcycles)
  return unscaledvec(x, sh), (iterations=its, residual=norm(A(x) - b) / norm(b), converged=conv)
end

"""
    tc_triples(tc, t2, l2)

``T_3 = D_3^{-1} ⟨T|(H̄(1 + T_2))_c|Φ⟩``, ``E_3 = ⟨Φ|(H̄ T_3)_c|Φ⟩`` and ``dE = E_3 + 1/4 ℓ⋅dR_2`` with
``dR_2 = ⟨D|(H̄ T_3)_c + (H̄ T_2 T_3)_c|Φ⟩`` for the left vectors ``ℓ = Λ`` (TC-CCD(T)_Λ) and ``ℓ = T_2``.
"""
function tc_triples(tc::TCHubbardCC, t2, l2)
  f = tc.f
  D3 = mt_from_func(tc.sp, tc.L3, o -> f[o[1]] + f[o[2]] + f[o[3]] - f[o[4]] - f[o[5]] - f[o[6]])
  t3 = [_divide.(x, D3) for x in evaluate(tc, :t3drv; t2)]
  e3 = evaluate(tc, :e3; t3)[1][]
  dr2 = evaluate(tc, :dr2; t2, t3)
  return (E3=e3, dE_Lambda=e3 + 0.25 * blockdot(l2, dr2), dE_T2=e3 + 0.25 * blockdot(t2, dr2), t3=t3)
end
