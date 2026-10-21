# TC-CCD, Λ and TC-CCD(T)_Λ: setup, residuals, solvers.

"""
    TCHubbardCC(lat, nelec, U, J; method=:ccd, symmetry=true, spinadapt=true)

TC-CCD (`method=:ccd`) or TC-DCD (`method=:dcd`) equations for the closed-shell RHF determinant of `nelec`
electrons on lattice `lat` with on-site repulsion `U` and correlation parameter `J` (``τ = J Σ_i n_{i↑} n_{i↓}``).

TC-DCD is Molpro's `ugjkdcd` with SPINADAPT=2: the quadratic ladder dropped, the mosaics halved, the quadratic ring
and crossed ring with the spin-free direct integral ``(ck|dl) = A[kα lβ cα dβ]`` of the antisymmetrised effective
integral A in all spin blocks; the three-body terms as in TC-CCD. Λ and the triples follow from its equations.

Contents: the evaluation plans of the doubles kinds of terms, the Fock diagonal `f` (normal-ordered TC Fock
operator, over the orbitals), the reference energy `eref` and the doubles denominators `D2`
(``f_i + f_j - f_a - f_b``); the triples plans are built on first use (`lazy`).

Doubles are given as canonical blocks `[αα, αβ]` (arrays over i, j, a; b follows from momentum conservation).

Switches (the defaults are the fast paths; `false` gives the plain evaluation, for checks):
- `symmetry`: the lattice point group ([`point_group`](@ref)). The doubles kinds are assembled on one entry per orbit
  and copied onto the orbit (the solvers keep the amplitudes symmetric); the triples are summed over the orbit
  representatives of the slice index, weighted by the orbit sizes.
- `spinadapt`: closed-shell singlet relations. The doubles kinds are evaluated for the block αβ only, with
  ``X_{αα} = X_{αβ} - P_{ij} X_{αβ}`` (the solvers keep the amplitudes singlet); the triples are built for the block
  aab only (slices over k), the aaa block included through ``T_3^{aaa} = T_3^{abc} - T_3^{acb} - T_3^{cba}`` (aab).
"""
struct TCHubbardCC
  lat::KLattice
  nelec::Int
  U::Float64
  J::Float64
  sp::MomSpaces
  L2::MTLayout
  layouts::Dict{Symbol,MTLayout}
  wv::Dict{Tuple{Int,Char},Vector{Float64}}
  plans::Dict{Symbol,KindPlan}
  f::Vector{Float64}
  eref::Float64
  D2::Array{Float64,3}
  sym::DoublesSymmetry
  method::Symbol
  kinds::Dict{Symbol,Symbol}    # residual, Jacobian and transposed Jacobian kinds of the method
  lazy::Dict{Any,Any}
  symmetry::Bool
  spinadapt::Bool
  pg::Vector{Vector{Int}}       # point-group orbital permutations (only the identity without `symmetry`)
  symt::Union{Nothing,SymTable} # orbits of the doubles entries (`symmetry`)
  abonly::Set{Symbol}           # doubles kinds evaluated for the αβ block only (`spinadapt`)
end

const METHOD_KINDS = Dict(:ccd => Dict(:r2 => :r2, :jd => :jd, :gL => :gL),
                          :dcd => Dict(:r2 => :r2d, :jd => :jdd, :gL => :gLd))
const SHARED_KINDS = (:eref, :energy, :gE, :fo, :fv)
const T3_KINDS = (:t3drv, :l3e, :l3d)        # triples slice by slice (no stored T3)
const STORED_KINDS = (:t3drv, :e3, :dr2)     # triples with a stored T3 (small lattices, checks)

"""
    ham_pieces_function(lat, sp, U, J)

Function giving the separable pieces of a skeleton. The TC-DCD factor `s` gets 4 × the pieces of the αβ block of the
energy gradient (gE), with its indices k, l, c, d on the gradient's outputs.
"""
function ham_pieces_function(lat::KLattice, sp::MomSpaces, U, J)
  fun = one_leg_functions(lat)
  a, b = exp(-J) - 1.0, exp(J) - 1.0
  occ = sp.orbs['o']
  gab = only(filter(sk -> sk.outblock == 2, tc_skeletons()[:gE]))
  spieces = [(4c, sort!([(l, fid) for (l, fid) in f])) for (c, f) in skeleton_pieces(gab, fun, occ, U, a, b, lat.M, lat.hops)]
  return sk -> skeleton_pieces(sk, fun, occ, U, a, b, lat.M, lat.hops, spieces)
end

function TCHubbardCC(lat::KLattice, nelec::Integer, U::Real, J::Real; method::Symbol=:ccd, symmetry::Bool=true,
                     spinadapt::Bool=true)
  haskey(METHOD_KINDS, method) || error("unknown method $method (:ccd or :dcd)")
  (iseven(nelec) && 0 < nelec ÷ 2 <= lat.M) || error("closed shell needed: $nelec electrons on $(lat.M) sites")
  nocc = nelec ÷ 2
  if nocc < lat.M && lat.eps[nocc+1] - lat.eps[nocc] < 1e-9
    error("open shell: $nelec electrons, closed shells $(closed_shells(lat))")
  end
  sp = MomSpaces(lat, nocc)
  L2 = MTLayout(sp, "oovv", (-1, -1, 1, 1))
  layouts = Dict(:t2 => L2, :d2 => L2, :l2 => L2)
  wv = Dict{Tuple{Int,Char},Vector{Float64}}()
  for s in ('o', 'v')
    wv[(0, s)] = ones(spacesize(sp, s))
    for (n, f) in enumerate(one_leg_functions(lat))
      wv[(n, s)] = f[sp.orbs[s]]
    end
  end
  pieces = ham_pieces_function(lat, sp, U, J)
  kinds = METHOD_KINDS[method]
  plans = Dict{Symbol,KindPlan}()
  sks = tc_skeletons()
  klist = collect((SHARED_KINDS..., values(kinds)...))
  abonly = spinadapt ? Set(k for k in klist if KIND_OUT[k][1] == "oovv") : Set{Symbol}()
  kplans = Vector{KindPlan}(undef, length(klist))
  Threads.@threads :dynamic for n in eachindex(klist)        # the plans of the kinds are independent
    spaces, dirs, nb = KIND_OUT[klist[n]]
    sk = klist[n] in abonly ? filter(x -> x.outblock == 2, sks[klist[n]]) : sks[klist[n]]
    kplans[n] = KindPlan(sk, MTLayout(sp, spaces, dirs), nb, layouts, wv, pieces; sp)
  end
  for (n, kind) in enumerate(klist)
    plans[kind] = kplans[n]
  end
  pg = symmetry ? point_group(lat) : [collect(1:lat.M)]
  symt = length(pg) > 1 ? SymTable(L2, sp, pg) : nothing
  none = Dict{Symbol,Any}()
  f = zeros(lat.M)
  f[sp.orbs['o']] .= -evaluate(plans[:fo], layouts, wv, none)[1]
  f[sp.orbs['v']] .= evaluate(plans[:fv], layouts, wv, none)[1]
  eref = evaluate(plans[:eref], layouts, wv, none)[1][]
  D2 = mt_from_func(sp, L2, o -> f[o[1]] + f[o[2]] - f[o[3]] - f[o[4]])
  return TCHubbardCC(lat, nelec, Float64(U), Float64(J), sp, L2, layouts, wv, plans, f, eref, D2, DoublesSymmetry(L2),
                     method, kinds, Dict{Any,Any}(), symmetry, spinadapt, pg, symt, abonly)
end

"""
    evaluate(tc, kind; amps...)

A kind of terms for the amplitudes `amps`: doubles kinds on the point-group representatives only (`symmetry`, then
copied onto the orbits) and for the αβ block only (`spinadapt`, then ``X_{αα} = X_{αβ} - P_{ij} X_{αβ}``); exact for
symmetric singlet amplitudes.
"""
function evaluate(tc::TCHubbardCC, kind::Symbol; amps...)
  K = tc.plans[kind]
  ent = K.layout.spaces == "oovv" && tc.symt !== nothing ? tc.symt.reps : nothing
  out = evaluate(K, tc.layouts, tc.wv, Dict{Symbol,Any}(amps); entries=ent)
  ent === nothing || fill_orbits!(out, tc.symt)
  if kind in tc.abonly
    ij = tc.sym.ij
    @inbounds for n in eachindex(ij)
      ij[n] == 0 || (out[1][n] = out[2][n] - out[2][ij[n]])
    end
  end
  return out
end

"""
    project(tc, X)

Doubles projected onto the amplitudes the equations act on: physical (antisymmetric, spin-flip symmetric; with
`spinadapt` singlet) and, with `symmetry`, invariant under the point group.
"""
function project(tc::TCHubbardCC, X)
  Y = tc.spinadapt ? singlet(X, tc.sym) : physical(X, tc.sym)
  return tc.symt === nothing ? Y : symmetrize(Y, tc.symt)
end

""" energy ``E_{ref} + ⟨Φ|(H̄ T_2)_c|Φ⟩`` (TC-CCD and TC-DCD) """
tc_energy(tc::TCHubbardCC, t2) = tc.eref + evaluate(tc, :energy; t2)[1][]

""" doubles residual (canonical blocks): ``⟨D|(H̄ e^{T_2})_c|Φ⟩`` for TC-CCD, its DCD form for TC-DCD """
tc_residual(tc::TCHubbardCC, t2) = evaluate(tc, tc.kinds[:r2]; t2)

""" Jacobian of the residual applied to `d2` """
tc_jacobian(tc::TCHubbardCC, t2, d2) = evaluate(tc, tc.kinds[:jd]; t2, d2)

""" transposed Jacobian applied to the left vector `l2` (Lagrangian ``E + 1/4 Σ λ R``) """
tc_jacobian_t(tc::TCHubbardCC, t2, l2) = evaluate(tc, tc.kinds[:gL]; t2, l2)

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
`kcc_tcm.py`, in the space of physical amplitudes (Jacobian, residual and updates projected, see
[`DoublesSymmetry`](@ref)). Returns the amplitudes and (iterations, residual, converged).
"""
function solve_tcccd(tc::TCHubbardCC; t2=nothing, tol=1e-10, maxit=30, verbose=true)
  phys(X) = project(tc, X)
  t2 = phys(t2 === nothing ? first_order(tc) : t2)
  sh = size(tc.D2)
  prec = _preconditioner(tc)
  R = phys(tc_residual(tc, t2))
  res = sqrt(blockdot(R, R))
  it, nkry = 0, 0
  t0 = time_ns()
  verbose && println("Iter       |R|          Energy            GMRES   Time")
  for outer it in 0:maxit-1
    res = sqrt(blockdot(R, R))
    verbose && @printf("%3i   %10.2e   %18.12f   %5i  %6.2f\n", it, res, tc_energy(tc, t2), nkry, (time_ns() - t0) / 1e9)
    res < tol && break
    Jop = let t = t2
      v -> scaledvec(phys(tc_jacobian(tc, t, phys(unscaledvec(v, sh)))))
    end
    dx, nkry, _ = gmres(Jop, -scaledvec(R), prec; rtol=min(1e-3, 0.1 * res), restart=60, maxcycles=10)
    step = 1.0
    tn, Rn = t2, R
    while step > 1e-3
      tn = phys(blocklin((1.0, t2), (step, unscaledvec(dx, sh))))
      Rn = phys(tc_residual(tc, tn))
      sqrt(blockdot(Rn, Rn)) < res && break
      step /= 2
    end
    t2, R = tn, Rn
  end
  return t2, (iterations=it + 1, residual=res, converged=res < tol)
end

"""
    solve_lambda(tc, t2; rtol=1e-10, maxcycles=40)

Λ equations ``J^T λ = -∂E/∂T_2`` by GMRES (Fock-denominator preconditioner), as `solve_lambda` of `kcc_tcm.py`,
in the space of physical amplitudes.
"""
function solve_lambda(tc::TCHubbardCC, t2; rtol=1e-10, maxcycles=40)
  sh = size(tc.D2)
  phys(X) = project(tc, X)
  A(v) = scaledvec(phys(tc_jacobian_t(tc, t2, phys(unscaledvec(v, sh)))))
  b = scaledvec(phys(tc_lambda_rhs(tc, t2)))
  x, its, conv = gmres(A, b, _preconditioner(tc); rtol, restart=60, maxcycles)
  return phys(unscaledvec(x, sh)), (iterations=its, residual=norm(A(x) - b) / norm(b), converged=conv)
end

"""
    tc_triples(tc, t2, l2; slicemem=1.0e9, spinadapt=tc.spinadapt, symmetry=tc.symmetry, merge=true)

TC-CCD(T)_Λ without storing T3: ``T_3 = D_3^{-1} ⟨T|(H̄(1 + T_2))_c|Φ⟩``, ``E_3 = ⟨Φ|(H̄ T_3)_c|Φ⟩`` and
``dE = E_3 + 1/4 ℓ⋅dR_2`` with ``dR_2 = ⟨D|(H̄ T_3)_c + (H̄ T_2 T_3)_c|Φ⟩`` for the left vectors ``ℓ = Λ``
(TC-CCD(T)_Λ) and ``ℓ = T_2``.

All three are linear in T3: ``E_3 = T_3⋅L_e`` and ``1/4 ℓ⋅dR_2 = T_3⋅L_d(ℓ)`` with the left triples vectors (the
generated gradients of E3 and of 1/4 ℓ⋅dR2 with respect to T3, output blocks folded onto the canonical ones). T3 and
the left vectors are built one slice (`w` positions of one index of T3_{ijk}^{abc}) at a time, and every group of
skeletons is one GEMM per conserved momentum.
- `spinadapt`: slices over k, only the block aab, and the aaa block through the singlet relations (see
  [`t3_dot`](@ref)); otherwise slices over b and both blocks.
- `symmetry`: only the orbit representatives of the slice index, each slice sum weighted by its orbit size (T3 and the
  left vectors are invariant under the point group).
- `merge`: pieces of a group with the same factor on one side merged before the GEMM (see [`T3Group`](@ref)).
Memory: four slices of `w` times the entries per position (``n_o^2 n_v^2`` over k, ``n_o^3 n_v`` over b; `w` from
`slicemem` bytes, at least 1) and doubles-sized arrays.
"""
function tc_triples(tc::TCHubbardCC, t2, l2; slicemem=1.0e9, spinadapt=tc.spinadapt, symmetry=tc.symmetry, merge=true)
  sp = tc.sp
  o, v = spacesize(sp, 'o'), spacesize(sp, 'v')
  leg = spinadapt ? 3 : 5
  space = T3SPACES[leg]
  pos, wgt = symmetry ? orbit_reps(sp, space, tc.pg) : (collect(1:spacesize(sp, space)), ones(spacesize(sp, space)))
  len = spinadapt ? o^2 * v^2 : o^3 * v
  z = T3Slicing(sp, leg, pos, wgt, clamp(floor(Int, slicemem / (32 * len)), 1, length(pos)))
  blocks = spinadapt ? (2,) : (1, 2)
  T = t3_setup(tc, z, blocks; merge)
  parts = ((:t3drv, Dict{Symbol,Any}(:t2 => t2)), (:l3e, Dict{Symbol,Any}()),
           (:l3d, Dict{Symbol,Any}(:t2 => t2, :l2 => l2)), (:l3d, Dict{Symbol,Any}(:t2 => t2, :l2 => t2)))
  return single_threaded_blas() do
    data = map(parts) do (kind, amps)
      K = T[kind]
      mv, pv = components(K.plan, tc.layouts, tc.wv, amps; need=K.need)
      [(g, T3GroupData(g, mv, pv, amps, tc.wv)) for g in K.groups]
    end
    groups = [g for (g, _) in vcat(data...)]
    inner(g) = g.compress ? length(g.sources) : length(g.coef)
    nxr = maximum((inner(g) * g.rows.maxlen for g in groups); init=1)
    nxc = maximum((inner(g) * g.cols.maxlen for g in groups); init=1)
    nout = maximum((g.rows.maxlen * g.cols.maxlen for g in groups); init=1)
    bufs = [T3Buffers(zeros(nxr), zeros(nxc), zeros(nout)) for _ in 1:Threads.nthreads()]
    slices = [zeros(z.len * z.w) for _ in 1:4]
    E3 = dEl = dEt = 0.0
    for blk in blocks, s in 0:z.nslices-1
      foreach(x -> fill!(x, 0.0), slices)
      for (n, d) in enumerate(data), (g, gd) in d
        g.block == blk && t3_accumulate!(slices[n], g, s, gd, sp, tc.wv, bufs)
      end
      e, l, t = t3_dot(slices..., sp, z, s, tc.f; spin=spinadapt)
      E3 += e
      dEl += l
      dEt += t
    end
    (E3=E3, dE_Lambda=E3 + dEl, dE_T2=E3 + dEt)
  end
end

""" plans and groups of the sliced triples for the slicing `z` and the output blocks `blocks` (built on first use) """
function t3_setup(tc::TCHubbardCC, z::T3Slicing, blocks; merge=true)
  return get!(tc.lazy, (:sliced, z.leg, z.pos, z.w, blocks, merge)) do
    o, v = spacesize(tc.sp, 'o'), spacesize(tc.sp, 'v')
    dims = MTLayout(T3SPACES, [o, o, o, v, v, v], zeros(Int32, 0))      # dimensions only, no T3 layout array
    pieces = ham_pieces_function(tc.lat, tc.sp, tc.U, tc.J)
    sks = tc_skeletons()
    # plans and group specs of the kinds, then the distinct sides, on the Julia threads
    work = map(T3_KINDS) do kind
      Threads.@spawn begin
        local K = KindPlan(sks[kind], dims, 2, tc.layouts, tc.wv, pieces; sp=tc.sp)
        (K, t3_group_specs(K, z; blocks, merge))
      end
    end
    res = fetch.(work)
    keys = unique([key for (_, specs) in res for x in specs for key in (x.rkey, x.ckey)])
    built = Vector{T3Side}(undef, length(keys))
    Threads.@threads :dynamic for n in eachindex(keys)
      built[n] = T3Side(tc.sp, keys[n][1], z; flow0=keys[n][2])
    end
    sides = Dict(zip(keys, built))
    Dict(kind => (G = [t3_group(x, sides) for x in specs]; (plan=K, groups=G, need=t3_needed(K, G)))
         for (kind, (K, specs)) in zip(T3_KINDS, res))
  end
end

""" runs `f` with one BLAS thread: the many small and medium GEMMs are distributed over the Julia tasks instead """
function single_threaded_blas(f)
  nb = BLAS.get_num_threads()
  BLAS.set_num_threads(1)
  try
    return f()
  finally
    BLAS.set_num_threads(nb)
  end
end

"""
    tc_triples_stored(tc, t2, l2)

The same triples with the whole T3 stored and the doubles feedback ``dR_2`` formed explicitly (as `triples` of
`kcc_tcm.py`); for small lattices and as a check of [`tc_triples`](@ref). Also returns `t3` (canonical blocks).
"""
function tc_triples_stored(tc::TCHubbardCC, t2, l2)
  S = get!(tc.lazy, :stored) do
    L3 = MTLayout(tc.sp, T3SPACES, T3DIRS)
    layouts = merge(tc.layouts, Dict(:t3 => L3))
    pieces = ham_pieces_function(tc.lat, tc.sp, tc.U, tc.J)
    plans = Dict(kind => KindPlan(tc_skeletons()[kind], MTLayout(tc.sp, KIND_OUT[kind][1], KIND_OUT[kind][2]),
                                  KIND_OUT[kind][3], layouts, tc.wv, pieces) for kind in STORED_KINDS)
    (L3=L3, layouts=layouts, plans=plans)
  end
  ev(kind; amps...) = evaluate(S.plans[kind], S.layouts, tc.wv, Dict{Symbol,Any}(amps))
  f = tc.f
  D3 = mt_from_func(tc.sp, S.L3, o -> f[o[1]] + f[o[2]] + f[o[3]] - f[o[4]] - f[o[5]] - f[o[6]])
  t3 = [_divide.(x, D3) for x in ev(:t3drv; t2)]
  e3 = ev(:e3; t3)[1][]
  dr2 = ev(:dr2; t2, t3)
  return (E3=e3, dE_Lambda=e3 + 0.25 * blockdot(l2, dr2), dE_T2=e3 + 0.25 * blockdot(t2, dr2), t3=t3)
end
