# Separable pieces of the Hamiltonian factors and evaluation of the skeletons.
#
# A piece is a coefficient times one-leg functions of the momenta on some indices of the Hamiltonian factor (times
# momentum conservation). In a term, the conservation at the Hamiltonian vertex follows from that of the amplitudes
# and of the output, so the vertex legs of each amplitude are summed independently (weighted marginal), and the term
# is a product of the marginals and of the functions on the output legs attached to the vertex.

const FEPS = 1
fcos(h) = 2h
fsin(h) = 2h + 1

"""
    one_leg_functions(lat)

One-leg functions over all orbitals: the band energy, and cos, sin of ``k⋅v`` for every hop `v`.
"""
function one_leg_functions(lat::KLattice)
  f = [copy(lat.eps)]
  for (v, _) in lat.hops
    push!(f, [cos(dot(k, v)) for k in lat.k], [sin(dot(k, v)) for k in lat.k])
  end
  return f
end

"""
    ham_pieces(name, isU, U, a, b, M, hops)

Separable pieces (coefficient, [(index, function)]) of a factor of the bare TC Hamiltonian:
- ``h = ε(k_p)``,
- ``g = (U [↑↓↑↓] + a ε(k_r) + b ε(k_p))/M``,
- ``w = (ab/M^2) ε(k_p + k_q - k_t) = (ab/M^2) Σ_v (-2t_v) \\cos(α + β - γ)`` with ``α = k_p⋅v``,
  ``β = k_q⋅v``, ``γ = k_t⋅v`` and ``\\cos(α+β-γ) = cα cβ cγ - sα sβ cγ + sα cβ sγ + cα sβ sγ``.
"""
function ham_pieces(name::Char, isU::Bool, U, a, b, M, hops)
  P = Tuple{Float64,Vector{Tuple{Int,Int}}}[]
  if name == 'h'
    push!(P, (1.0, [(1, FEPS)]))
  elseif name == 'g'
    isU && push!(P, (U / M, Tuple{Int,Int}[]))
    push!(P, (a / M, [(3, FEPS)]), (b / M, [(1, FEPS)]))
  elseif name == 'w'
    for (n, (_, t)) in enumerate(hops)
      c0 = a * b / M^2 * (-2t)
      C, S = fcos(n), fsin(n)
      push!(P, (c0, [(1, C), (2, C), (5, C)]), (-c0, [(1, S), (2, S), (5, C)]),
            (c0, [(1, S), (2, C), (5, S)]), (c0, [(1, C), (2, S), (5, S)]))
    end
  else
    error("unknown Hamiltonian factor $name")
  end
  return P
end

"""
    skeleton_pieces(sk, fun, occ, U, a, b, M, hops)

Pieces of all Hamiltonian factors of a skeleton, the traced index pairs summed over the occupied orbitals, merged
by their functions on the skeleton letters: [(coefficient, letter => function)].
"""
function skeleton_pieces(sk::Skeleton, fun, occ, U, a, b, M, hops)
  acc = Dict{Vector{Tuple{Int,Int}},Float64}()
  for h in sk.hams, (c, fl) in ham_pieces(h.name, h.isU, U, a, b, M, hops)
    coef = c * h.coef
    fpos = Dict(fl)
    sig = Tuple{Int,Int}[]
    for (x, lx) in enumerate(h.legs)
      if lx < 0
        y = findnext(==(lx), h.legs, x + 1)
        y === nothing && continue
        fx, fy = get(fpos, x, 0), get(fpos, y, 0)
        coef *= sum((fx == 0 ? 1.0 : fun[fx][i]) * (fy == 0 ? 1.0 : fun[fy][i]) for i in occ)
      elseif haskey(fpos, x)
        push!(sig, (lx, fpos[x]))
      end
    end
    sort!(sig)
    acc[sig] = get(acc, sig, 0.0) + coef
  end
  return [(c, Dict(s)) for (s, c) in sort!(collect(acc); by=first) if c != 0.0]
end

# ----------------------------------------------------------------------------- plans
"""
Weighted marginal of an amplitude factor: per leg the weight (one-leg function, space; function 0: weight 1) and
the stride in the result (0: the leg is summed).
"""
struct MargSpec
  name::Symbol
  block::Int
  w::Vector{Tuple{Int,Char}}
  strides::Vector{Int}
  len::Int
end

""" product of two marginals over their link legs: A over (outputs of A, links), B over (links, outputs of B) """
struct PairSpec
  a::Int
  b::Int
  dl::Int               # size of the link legs
  dims::Vector{Int}     # sizes of the outputs of A, then of B
  perm::Vector{Int}     # to ascending output letters (empty: already in order)
end

""" one connected group of amplitude factors: per piece its marginal (> 0) or pair (< 0) """
struct CompPlan
  ids::Vector{Int}
  strides::Vector{Int}  # stride of every output letter in the group's array (0: not in it)
  len::Int
end

struct SkelPlan
  outblock::Int
  comps::Vector{CompPlan}
  coef::Vector{Float64}                    # per piece
  W::Vector{Tuple{Matrix{Float64},Int}}    # one-leg functions on output legs at the vertex: (pieces x positions, leg)
end

struct KindPlan
  layout::MTLayout
  nblocks::Int
  margs::Vector{MargSpec}
  pairs::Vector{PairSpec}
  skels::Vector{SkelPlan}
end

# output legs of the kinds: spaces, directions, number of canonical blocks
const KIND_OUT = Dict(:eref => ("", Int[], 1), :energy => ("", Int[], 1), :e3 => ("", Int[], 1),
                      :r2 => ("oovv", [-1, -1, 1, 1], 2), :jd => ("oovv", [-1, -1, 1, 1], 2),
                      :gE => ("oovv", [-1, -1, 1, 1], 2), :gL => ("oovv", [-1, -1, 1, 1], 2),
                      :dr2 => ("oovv", [-1, -1, 1, 1], 2), :t3drv => ("ooovvv", [-1, -1, -1, 1, 1, 1], 2),
                      :fo => ("oo", [1, -1], 1), :fv => ("vv", [1, -1], 1))

""" groups of amplitude factors linked by shared letters """
function linked_groups(sk::Skeleton)
  na = length(sk.amps)
  root = collect(1:na)
  find(i) = root[i] == i ? i : find(root[i])
  for i in 1:na, j in i+1:na
    isempty(intersect(sk.amps[i].legs, sk.amps[j].legs)) || (root[find(j)] = find(i))
  end
  groups = [[i for i in 1:na if find(i) == r] for r in unique(find.(1:na))]
  all(g -> length(g) <= 2, groups) || error("more than two linked amplitudes in one term")
  return groups
end

"""
    KindPlan(skels, Lout, nblocks, layouts, wv, pieces)

Evaluation plan of one kind of terms: the distinct marginals and pairs of all skeletons and pieces, and per skeleton
the coefficients, the marginals of its groups and the one-leg functions on the output legs at the vertex.
`pieces(sk)` gives the separable pieces of a skeleton.
"""
function KindPlan(skels::Vector{Skeleton}, Lout::MTLayout, nblocks::Int, layouts, wv, pieces)
  margs, mid = MargSpec[], Dict{Any,Int}()
  pairs, pid = PairSpec[], Dict{Any,Int}()
  function margid(A::AmpRef, keep::Vector{Int}, f::Dict{Int,Int})
    L = layouts[A.name]
    w = [(A.legs[q] in keep ? 0 : get(f, A.legs[q], 0), L.spaces[q]) for q in eachindex(A.legs)]
    kpos = [findfirst(==(l), A.legs) for l in keep]
    return get!(mid, (A.name, A.block, w, kpos)) do
      strides = zeros(Int, length(A.legs))
      s = 1
      for q in kpos
        strides[q] = s
        s *= L.dims[q]
      end
      push!(margs, MargSpec(A.name, A.block, w, strides, s))
      length(margs)
    end
  end
  plans = SkelPlan[]
  for sk in skels
    pcs = pieces(sk)
    isempty(pcs) && continue
    comps = CompPlan[]
    for g in linked_groups(sk)
      outs = sort([l for i in g for l in sk.amps[i].legs if l <= sk.nout])
      strides = zeros(Int, sk.nout)
      s = 1
      for l in outs
        strides[l] = s
        s *= Lout.dims[l]
      end
      if length(g) == 1
        ids = [margid(sk.amps[g[1]], outs, f) for (_, f) in pcs]
      else
        A, B = sk.amps[g[1]], sk.amps[g[2]]
        links = sort(intersect(A.legs, B.legs))
        oa = [l for l in outs if l in A.legs]
        ob = [l for l in outs if l in B.legs]
        order = vcat(oa, ob)
        perm = [findfirst(==(l), order) for l in outs]
        dl = prod((layouts[A.name].dims[findfirst(==(l), A.legs)] for l in links); init=1)
        ids = map(pcs) do (_, f)
          ia, ib = margid(A, vcat(oa, links), f), margid(B, vcat(links, ob), f)
          -get!(pid, (ia, ib, perm)) do
            push!(pairs, PairSpec(ia, ib, dl, [Lout.dims[l] for l in order], issorted(perm) ? Int[] : perm))
            length(pairs)
          end
        end
      end
      push!(comps, CompPlan(ids, strides, s))
    end
    inamp = Set(l for x in sk.amps for l in x.legs)
    W = Tuple{Matrix{Float64},Int}[]
    for l in 1:sk.nout
      l in inamp && continue
      X = ones(length(pcs), Lout.dims[l])
      for (k, (_, f)) in enumerate(pcs)
        fid = get(f, l, 0)
        fid == 0 || (X[k, :] .= wv[(fid, Lout.spaces[l])])
      end
      push!(W, (X, l))
    end
    push!(plans, SkelPlan(sk.outblock, comps, [c for (c, _) in pcs], W))
  end
  return KindPlan(Lout, nblocks, margs, pairs, plans)
end

# ----------------------------------------------------------------------------- kernels
@inline _lin(s::NTuple{N,Int}, pos::NTuple{N,Int}) where {N} = 1 + sum(ntuple(l -> s[l] * (pos[l] - 1), Val(N)))
@inline _wt(::Tuple{}, pos) = 1.0
@inline _wt(w::Tuple, pos) = @inbounds w[1][pos[1]] * _wt(Base.tail(w), Base.tail(pos))
@inline _cprod(::Tuple{}, ci, p) = 1.0
@inline _cprod(C::Tuple, ci, p) = @inbounds C[1][1][p, ci[1]] * _cprod(Base.tail(C), Base.tail(ci), p)
@inline _wprod(::Tuple{}, wi, p) = 1.0
@inline _wprod(W::Tuple, wi, p) = @inbounds W[1][1][p, wi[1]] * _wprod(Base.tail(W), Base.tail(wi), p)

"""
    marginal!(R, A, lastpos, w, s)

``R[1 + Σ_l s_l (p_l - 1)] += Π_l w_l[p_l] A[p]`` over the entries of a layout (``p_l``: position of leg `l`);
legs with stride 0 are summed.
"""
function marginal!(R::Vector{Float64}, A::Array{Float64,N1}, lp::Array{Int32,N1}, w::NTuple{N,Vector{Float64}},
                   s::NTuple{N,Int}) where {N1,N}
  @inbounds for I in CartesianIndices(A)
    l = lp[I]
    l == 0 && continue
    pos = (Tuple(I)..., Int(l))
    R[_lin(s, pos)] += _wt(w, pos) * A[I]
  end
  return R
end

"""
    assemble!(O, lastpos, coef, C, W)

``O[p] += Σ_k coef_k Π_c C_c[k, idx_c(p)] Π_w W_w[k, p_{leg_w}]`` over the entries of the output layout, with the
group arrays `C` ((pieces x entries, strides per output leg)) and the one-leg functions `W` ((pieces x positions, leg)).
"""
function assemble!(O::Array{Float64,N1}, lp::Array{Int32,N1}, coef::Vector{Float64}, C::Tuple, W::Tuple) where {N1}
  P = length(coef)
  @inbounds for I in CartesianIndices(O)
    l = lp[I]
    l == 0 && continue
    pos = (Tuple(I)..., Int(l))
    ci = map(c -> _lin(c[2], pos), C)
    wi = map(w -> pos[w[2]], W)
    acc = 0.0
    for k in 1:P
      acc += coef[k] * _cprod(C, ci, k) * _wprod(W, wi, k)
    end
    O[I] += acc
  end
  return O
end

function assemble_scalar(coef::Vector{Float64}, C::Tuple)
  acc = 0.0
  ci = map(c -> 1, C)
  for k in eachindex(coef)
    acc += coef[k] * _cprod(C, ci, k)
  end
  return acc
end

# ----------------------------------------------------------------------------- evaluation
function eval_skeleton!(O::Array{Float64}, Lout::MTLayout, sk::SkelPlan, mv, pv)
  P = length(sk.coef)
  C = map(sk.comps) do c
    src = [id > 0 ? mv[id] : pv[-id] for id in c.ids]
    X = Matrix{Float64}(undef, P, c.len)
    @inbounds for j in 1:c.len, k in 1:P
      X[k, j] = src[k][j]
    end
    (X, Tuple(c.strides))
  end
  if isempty(Lout.dims)
    O[] += assemble_scalar(sk.coef, Tuple(C))
    return O
  end
  return assemble!(O, Lout.lastpos, sk.coef, Tuple(C), Tuple(sk.W))
end

"""
    evaluate(K, layouts, wv, amps)

Sum of all skeletons of a kind for the amplitudes `amps` (name => canonical blocks): the canonical output blocks.
Marginals, pairs and skeletons are distributed over the Julia threads.
"""
function evaluate(K::KindPlan, layouts, wv, amps::Dict{Symbol,Any})
  mv = Vector{Vector{Float64}}(undef, length(K.margs))
  Threads.@threads for i in eachindex(K.margs)
    m = K.margs[i]
    L = layouts[m.name]
    mv[i] = marginal!(zeros(m.len), amps[m.name][m.block], L.lastpos, Tuple(wv[x] for x in m.w), Tuple(m.strides))
  end
  pv = Vector{Vector{Float64}}(undef, length(K.pairs))
  Threads.@threads for j in eachindex(K.pairs)
    p = K.pairs[j]
    X = reshape(mv[p.a], :, p.dl) * reshape(mv[p.b], p.dl, :)
    pv[j] = isempty(p.perm) ? vec(X) : vec(permutedims(reshape(X, p.dims...), p.perm))
  end
  nt = max(min(Threads.nthreads(), length(K.skels)), 1)
  tasks = map(1:nt) do t
    Threads.@spawn begin
      local part = [newdata(K.layout) for _ in 1:K.nblocks]
      for n in t:nt:length(K.skels)
        local sk = K.skels[n]
        eval_skeleton!(part[sk.outblock], K.layout, sk, mv, pv)
      end
      part
    end
  end
  parts = fetch.(tasks)
  for p in parts[2:end], b in eachindex(parts[1])
    parts[1][b] .+= p[b]
  end
  return parts[1]
end
