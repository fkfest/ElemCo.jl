# Triples without a stored T3: the T3 driver and the left triples vector L3 built one slice at a time, with the sum
# over the pieces of a group of skeletons done as one matrix product per conserved momentum.
#
# T3 legs (i, j, k, a, b, c) with directions (-1, -1, -1, 1, 1, 1). A slice holds four legs (all but the slice leg
# and c, which follows from momentum conservation) for `w` positions of the slice leg (the slice width, from a memory
# budget): the slice leg is b (both spin blocks) or k (the spin-adapted triples, block aab only), and only the positions
# in `T3Slicing.pos` are computed (all, or the representatives of the point-group orbits). In a term with T3 output at
# most one amplitude component carries output legs; the other output legs are attached to the Hamiltonian vertex
# (one-leg functions of the pieces). The six legs are split into a row side, which contains the slice leg, and a column
# side, the component entirely on one side. A term is then  sum_k X_rows[k, r] X_cols[k, c]  with the pieces k as inner
# index, and momentum conservation pairs the rows of momentum Q with the columns of momentum -Q: one GEMM per Q and
# slice for a whole group of skeletons.

const T3SPACES = "ooovvv"
const T3DIRS = (-1, -1, -1, 1, 1, 1)

"""
    T3Slicing(sp, leg, pos, weight, w)

Slicing of T3 over the leg `leg` (3: k, 5: b): the computed positions `pos` of that leg with their weights (orbit
sizes, or 1), `slot[p]` the number of position p in `pos` (0: not computed), the slice width `w` (slots per slice),
the four legs stored in a slice with their strides (`stride[l]`, 0 for the slice leg and c) and the entries per slot.
"""
struct T3Slicing
  leg::Int
  pos::Vector{Int}
  weight::Vector{Float64}
  slot::Vector{Int}
  w::Int
  legs::NTuple{4,Int}
  stride::Vector{Int}
  len::Int
  nslices::Int
end

function T3Slicing(sp::MomSpaces, leg::Int, pos::Vector{Int}, weight::Vector{Float64}, w::Int)
  dims = [spacesize(sp, c) for c in T3SPACES]
  legs = Tuple(l for l in 1:5 if l != leg)
  stride = zeros(Int, 6)
  s = 1
  for l in legs
    stride[l] = s
    s *= dims[l]
  end
  slot = zeros(Int, dims[leg])
  slot[pos] .= 1:length(pos)
  return T3Slicing(leg, pos, weight, slot, w, legs, stride, s, cld(length(pos), w))
end

"""
    T3Side(sp, legs, z; flow0=false)

All position combinations of a set of T3 legs (ascending): positions `pos` (legs x combinations), offset `off` in a
slice of the slicing `z` (the stored legs and the slot of the slice leg within the slice), sorted by key ``s M + Q``
with the slice ``s = (slot - 1) ÷ w`` (sides with the slice leg; positions not in `z.pos` are dropped) or ``Q``
(without), where Q is the momentum (orbital) the legs carry; the combinations of a key are
`first[key]:first[key+1]-1`. With `flow0` only the combinations of zero momentum are kept (sides of a
momentum-conserving component).
"""
struct T3Side
  legs::Vector{Int}
  pos::Matrix{Int32}
  off::Vector{Int}
  first::Vector{Int}
  maxlen::Int
end

function T3Side(sp::MomSpaces, legs::Vector{Int}, z::T3Slicing; flow0=false)
  lat, M = sp.lat, sp.lat.M
  nl = length(legs)
  dims = [spacesize(sp, T3SPACES[l]) for l in legs]
  ib = something(findfirst(==(z.leg), legs), 0)
  # signed orbital of every leg position, its offset in a slice
  orb = [[T3DIRS[l] > 0 ? sp.orbs[T3SPACES[l]][p] : lat.neg[sp.orbs[T3SPACES[l]][p]] for p in 1:dims[m]] for (m, l) in enumerate(legs)]
  loff = [[l == z.leg ? (z.slot[p] == 0 ? 0 : z.len * ((z.slot[p] - 1) % z.w)) : z.stride[l] * (p - 1) for p in 1:dims[m]]
          for (m, l) in enumerate(legs)]
  N = prod(dims)
  keys = Vector{Int}(undef, N)
  flat = Matrix{Int32}(undef, nl, N)
  n = 0
  @inbounds for I in CartesianIndices(Tuple(dims))
    ib == 0 || z.slot[I[ib]] != 0 || continue
    flow = lat.zero
    for m in 1:nl
      flow = lat.add[flow, orb[m][I[m]]]
    end
    flow0 && flow != lat.zero && continue
    n += 1
    keys[n] = ib == 0 ? flow : ((z.slot[I[ib]] - 1) ÷ z.w) * M + flow
    for m in 1:nl
      flat[m, n] = I[m]
    end
  end
  # counting sort by key (stable)
  counts = zeros(Int, ib == 0 ? M : M * z.nslices)
  @inbounds for i in 1:n
    counts[keys[i]] += 1
  end
  first = cumsum(vcat(1, counts))
  next = first[1:end-1]
  pos = Matrix{Int32}(undef, nl, n)
  off = Vector{Int}(undef, n)
  @inbounds for i in 1:n
    j = next[keys[i]]
    next[keys[i]] += 1
    o_ = 0
    for m in 1:nl
      p = flat[m, i]
      pos[m, j] = p
      o_ += loff[m][p]
    end
    off[j] = o_
  end
  return T3Side(legs, pos, off, first, maximum(counts; init=0))
end

"""
Value of a distinct component on the combinations of its side: either a stored array (dense over the component
legs; `id`: marginal > 0 or pair < 0), or `direct` from the amplitude `name`/`block` (a marginal with at most one
summed leg, which then follows from momentum conservation and carries the weight `fid`): `amap[q]` is the side leg
of amplitude leg q (0 for the summed leg `summed`).
"""
struct CompSource
  id::Int
  direct::Bool
  name::Symbol
  block::Int
  amap::NTuple{4,Int}
  summed::Int
  fid::Int
end

"""
A group of skeletons of a kind with T3 output: same output block, component legs and row legs; their pieces are
stacked.
- `side`: the side holding the amplitude component (0: none, 1: rows, 2: columns); `cstr`: stride of every T3 leg
  in a stored component array (0 for the legs with one-leg functions).
- per piece the coefficient `coef`, the component `cid` (marginal > 0, pair < 0, 0: none) and the scalar
  components `sid`; `Wr`, `Wc`: per leg of a side the one-leg functions (pieces x positions; 0x0 for component legs).
- `compress`: the component side has no one-leg functions, so the pieces are summed per distinct component
  (`sources`, `pm`: source of every piece) before the GEMM.
- `mside` (otherwise): 1 or 2 if the pieces are merged into classes with the same factor on the rows or columns (the
  same component there and the same one-leg functions on its legs; `mpm`: class of every piece, `mrep`: one piece per
  class); the other side is summed per class (with the coefficients) before the GEMM, whose inner dimension is then
  the number of classes. 0: no merging.
"""
struct T3Group
  block::Int
  rows::T3Side
  cols::T3Side
  side::Int
  cstr::Vector{Int}
  coef::Vector{Float64}
  cid::Vector{Int}
  sid::Vector{Vector{Int}}
  Wr::Vector{Matrix{Float64}}
  Wc::Vector{Matrix{Float64}}
  compress::Bool
  sources::Vector{CompSource}
  pm::Vector{Int}
  mside::Int
  mpm::Vector{Int}
  mrep::Vector{Int}
end

"""
    t3_partition(S, leg)

Row and column legs for a component on the legs `S`: `S` lies on one side, filled up with the lowest other legs to
three legs, and the rows contain the slice leg `leg`.
"""
function t3_partition(S::Vector{Int}, leg::Int)
  fill_up(X, skip) = (for l in 1:6
                        length(X) >= 3 && break
                        (l in X || l == skip) || push!(X, l)
                      end; sort!(X))
  if leg in S
    R = fill_up(copy(S), 0)
    return R, setdiff(1:6, R)
  end
  C = fill_up(copy(S), leg)
  return setdiff(1:6, C), C
end

"""
    comp_source(K, id)

Source of a component (marginal or pair `id`) whose axes are the legs of its side.
"""
function comp_source(K::KindPlan, id::Int)
  id > 0 || return CompSource(id, false, :none, 0, (0, 0, 0, 0), 0, 0)
  m = K.margs[id]
  summed = findall(==(0), m.strides)
  (length(m.strides) == 4 && length(summed) <= 1) || return CompSource(id, false, :none, 0, (0, 0, 0, 0), 0, 0)
  amap = zeros(Int, 4)
  for (a, q) in enumerate(m.kpos)      # component axis a: amplitude leg q, side leg a (side legs = S)
    amap[q] = a
  end
  qs = isempty(summed) ? 0 : summed[1]
  return CompSource(id, true, m.name, m.block, Tuple(amap), qs, qs == 0 ? 0 : m.w[qs][1])
end

"""
    piece_classes(cid, W)

Classes of the pieces with the same factor on a side: the same component `cid` (`nothing`: no component there) and
the same one-leg functions (rows of the matrices `W` of the side's legs). Returns the class of every piece and one
piece per class.
"""
function piece_classes(cid, W::Vector{Matrix{Float64}})
  P = isempty(W) ? length(cid) : maximum(size(x, 1) for x in W; init=cid === nothing ? 0 : length(cid))
  ids = Dict{Any,Int}()
  pm = zeros(Int, P)
  reps = Int[]
  for k in 1:P
    key = (cid === nothing ? 0 : cid[k], [x[k, :] for x in W if !isempty(x)])
    pm[k] = get!(ids, key) do
      push!(reps, k)
      length(reps)
    end
  end
  return pm, reps
end

"""
    t3_groups(K, sp, sides, z; blocks=(1, 2), merge=true)

Groups of the skeletons of a plan with T3 output (slicing `z`), for the output blocks `blocks`. `sides` caches the
T3Side of every leg set. With `merge`, pieces with the same factor on one side are merged (see [`T3Group`](@ref)) when
that saves at least 20% of the inner dimension.
"""
function t3_groups(K::KindPlan, sp::MomSpaces, sides::Dict{Any,T3Side}, z::T3Slicing; blocks=(1, 2), merge=true)
  specs = t3_group_specs(K, z; blocks, merge)
  for x in specs, key in (x.rkey, x.ckey)
    haskey(sides, key) || (sides[key] = T3Side(sp, key[1], z; flow0=key[2]))
  end
  return [t3_group(x, sides) for x in specs]
end

""" a T3 group from its spec (see [`t3_group_specs`](@ref)) and the sides by (legs, flow0) """
t3_group(x, sides) = T3Group(x.block, sides[x.rkey], sides[x.ckey], x.side, x.cstr, x.coef, x.cid, x.sid, x.Wr, x.Wc,
                             x.compress, x.sources, x.pm, x.mside, x.mpm, x.mrep)

"""
    t3_group_specs(K, z; blocks=(1, 2), merge=true)

Everything of the groups of [`t3_groups`](@ref) but the sides, which are given by their keys (legs, flow0) `rkey`
and `ckey` (so that the sides of several kinds can be built together).
"""
function t3_group_specs(K::KindPlan, z::T3Slicing; blocks=(1, 2), merge=true)
  acc = Dict{Any,Any}()
  order = Any[]
  for sk in K.skels
    sk.outblock in blocks || continue
    big = [c for c in sk.comps if any(!=(0), c.strides)]
    small = [c for c in sk.comps if all(==(0), c.strides)]
    length(big) <= 1 || error("two amplitude components with output legs in a triples term")
    S = isempty(big) ? Int[] : findall(!=(0), big[1].strides)
    Wd = Dict(l => X for (X, l) in sk.W)
    sort(collect(keys(Wd))) == setdiff(1:6, S) || error("output legs of a triples term not covered")
    R, C = t3_partition(S, z.leg)
    key = (sk.outblock, S, R)
    if !haskey(acc, key)
      acc[key] = (S=S, R=R, C=C, cstr=isempty(big) ? zeros(Int, 6) : copy(big[1].strides), coef=Float64[],
                  cid=Int[], sid=Vector{Int}[], W=Dict(l => Matrix{Float64}[] for l in 1:6 if l ∉ S))
      push!(order, key)
    end
    g = acc[key]
    P = length(sk.coef)
    append!(g.coef, sk.coef)
    append!(g.cid, isempty(big) ? zeros(Int, P) : big[1].ids)
    append!(g.sid, [[c.ids[k] for c in small] for k in 1:P])
    for (l, list) in g.W
      push!(list, Wd[l])
    end
  end
  specs = Any[]
  for key in order
    g = acc[key]
    side = isempty(g.S) ? 0 : issubset(g.S, g.R) ? 1 : 2
    compress = side != 0 && (side == 1 ? g.R : g.C) == g.S
    mids = compress ? unique(g.cid) : Int[]
    sources = [comp_source(K, id) for id in mids]
    order_ = sortperm([(x.direct, x.name, x.block, x.amap, x.summed, x.fid) for x in sources])
    mids, sources = mids[order_], sources[order_]
    conserving = compress && all(x -> x.direct && x.summed == 0, sources)
    rkey, ckey = (g.R, conserving && side == 1), (g.C, conserving && side == 2)
    W(legs) = [l in g.S ? zeros(0, 0) : vcat(g.W[l]...) for l in legs]
    Wr, Wc = W(g.R), W(g.C)
    mside, mpm, mrep = 0, Int[], Int[]
    if merge && !compress && length(g.coef) > 1
      pr, rr = piece_classes(side == 1 ? g.cid : nothing, Wr)
      pc, rc = piece_classes(side == 2 ? g.cid : nothing, Wc)
      m = length(rr) <= length(rc) ? 1 : 2
      nc = m == 1 ? length(rr) : length(rc)
      if nc <= 0.8 * length(g.coef)
        mside, mpm, mrep = m, m == 1 ? pr : pc, m == 1 ? rr : rc
      end
    end
    push!(specs, (block=key[1], rkey=rkey, ckey=ckey, side=side, cstr=g.cstr, coef=g.coef, cid=g.cid, sid=g.sid, Wr=Wr,
                  Wc=Wc, compress=compress, sources=sources, pm=compress ? Vector{Int}(indexin(g.cid, mids)) : Int[],
                  mside=mside, mpm=mpm, mrep=mrep))
  end
  return specs
end

""" marginals of a plan that are needed as arrays by its T3 groups (scalars, stored components, pair factors) """
function t3_needed(K::KindPlan, groups::Vector{T3Group})
  need = falses(length(K.margs))
  for p in K.pairs
    need[p.b] = true
    p.blk === nothing && (need[p.a] = true)
  end
  for g in groups
    for s in g.sid, id in s
      id > 0 && (need[id] = true)
    end
    if g.compress
      for x in g.sources
        (x.id > 0 && !x.direct) && (need[x.id] = true)
      end
    else
      for id in g.cid
        id > 0 && (need[id] = true)
      end
    end
  end
  return need
end

"""
Per evaluation: coefficient times scalars per piece, the component arrays (stored) or amplitudes and weights of the
summed leg (direct), and whether a direct source has the same amplitude and leg map as the previous one.
"""
struct T3GroupData
  base::Vector{Float64}
  carr::Vector{Vector{Float64}}
  amp::Vector{Array{Float64,3}}
  wt::Vector{Vector{Float64}}
  same::Vector{Bool}
end

function T3GroupData(g::T3Group, mv, pv, amps, wv)
  val(id) = id > 0 ? mv[id] : pv[-id]
  base = copy(g.coef)
  for k in eachindex(base), s in g.sid[k]
    base[k] *= val(s)[1]
  end
  none = Array{Float64,3}(undef, 0, 0, 0)
  if g.compress
    xs = g.sources
    carr = [x.direct ? Float64[] : val(x.id) for x in xs]
    amp = [x.direct ? amps[x.name][x.block] : none for x in xs]
    wt = [x.direct && x.summed != 0 ? wv[(x.fid, x.summed <= 2 ? 'o' : 'v')] : Float64[] for x in xs]
    key(x) = (x.direct, x.name, x.block, x.amap, x.summed)
    same = [m > 1 && xs[m].direct && key(xs[m]) == key(xs[m-1]) for m in eachindex(xs)]
  else
    carr = [g.cid[k] == 0 ? Float64[] : val(g.cid[k]) for k in eachindex(base)]
    amp, wt, same = Array{Float64,3}[], Vector{Float64}[], Bool[]
  end
  return T3GroupData(base, carr, amp, wt, same)
end

"""
    t3_fill!(X, side, range, W, cstr, base, carr)

``X[k, n] = base_k (carr_k[component index] if cstr) Π_legs W_leg[k, p_leg]`` for the combinations `range` of a side
(`base === nothing`: 1).
"""
function t3_fill!(X::AbstractMatrix{Float64}, s::T3Side, range, W::Vector{Matrix{Float64}}, cstr, base, carr)
  P = size(X, 1)
  withc = cstr !== nothing
  @inbounds for (n, r) in enumerate(range)
    if withc
      ci = 1
      for m in eachindex(s.legs)
        ci += cstr[s.legs[m]] * (s.pos[m, r] - 1)
      end
      for k in 1:P
        X[k, n] = base[k] * carr[k][ci]
      end
    elseif base === nothing
      for k in 1:P
        X[k, n] = 1.0
      end
    else
      for k in 1:P
        X[k, n] = base[k]
      end
    end
    for m in eachindex(s.legs)
      Wm = W[m]
      isempty(Wm) && continue
      p = s.pos[m, r]
      for k in 1:P
        X[k, n] *= Wm[k, p]
      end
    end
  end
  return X
end

"""
    t3_fill_sources!(X, side, range, g, d, sp)

``X[m, n]``: value of distinct component m on the combination n of its side, from a stored array or directly from
the amplitude: legs (i, j, a, b) with directions (-1, -1, 1, 1), the summed leg (or, without one, the last leg as a
check) from momentum conservation, weighted by its one-leg function. Consecutive direct sources with the same
amplitude and leg map (`d.same`) share the conservation step.
"""
function t3_fill_sources!(X::AbstractMatrix{Float64}, s::T3Side, range, g::T3Group, d::T3GroupData, sp::MomSpaces)
  lat = sp.lat
  add, neg = lat.add, lat.neg
  oo, ov = sp.orbs['o'], sp.orbs['v']
  po, pv = sp.pos['o'], sp.pos['v']
  nl = length(s.legs)
  cs = ntuple(a -> a <= nl ? g.cstr[s.legs[a]] : 0, Val(4))
  @inbounds for (n, r) in enumerate(range)
    ci = 1
    for a in 1:nl
      ci += cs[a] * (s.pos[a, r] - 1)
    end
    i1 = i2 = i3 = wp = 0
    ok = false
    for (m, x) in enumerate(g.sources)
      if !x.direct
        X[m, n] = d.carr[m][ci]
        continue
      end
      if !d.same[m]
        a1, a2, a3, a4 = x.amap
        p1 = a1 == 0 ? 0 : Int(s.pos[a1, r])
        p2 = a2 == 0 ? 0 : Int(s.pos[a2, r])
        p3 = a3 == 0 ? 0 : Int(s.pos[a3, r])
        p4 = a4 == 0 ? 0 : Int(s.pos[a4, r])
        qx = x.summed == 0 ? 4 : x.summed
        flow = lat.zero
        qx == 1 || (flow = add[flow, neg[oo[p1]]])
        qx == 2 || (flow = add[flow, neg[oo[p2]]])
        qx == 3 || (flow = add[flow, ov[p3]])
        qx == 4 || (flow = add[flow, ov[p4]])
        px = Int(qx <= 2 ? po[flow] : pv[neg[flow]])
        ok = px != 0 && (x.summed != 0 || px == p4)
        qx == 1 && (p1 = px)
        qx == 2 && (p2 = px)
        qx == 3 && (p3 = px)
        i1, i2, i3, wp = p1, p2, p3, px
      end
      X[m, n] = !ok ? 0.0 : x.summed == 0 ? d.amp[m][i1, i2, i3] : d.wt[m][wp] * d.amp[m][i1, i2, i3]
    end
  end
  return X
end

"""
    t3_fill_merged!(X, side, range, W, cstr, carr, reps)

``X[m, n] = (carr_r[component index] if cstr) Π_legs W_leg[r, p_leg]`` with the piece r = reps[m] of every class.
"""
function t3_fill_merged!(X::AbstractMatrix{Float64}, s::T3Side, range, W::Vector{Matrix{Float64}}, cstr, carr, reps)
  withc = cstr !== nothing
  @inbounds for (n, r) in enumerate(range)
    ci = 1
    if withc
      for m in eachindex(s.legs)
        ci += cstr[s.legs[m]] * (s.pos[m, r] - 1)
      end
    end
    for (c, k) in enumerate(reps)
      x = withc ? carr[k][ci] : 1.0
      for m in eachindex(s.legs)
        Wm = W[m]
        isempty(Wm) || (x *= Wm[k, s.pos[m, r]])
      end
      X[c, n] = x
    end
  end
  return X
end

"""
    t3_fill_summed!(Y, side, range, W, cstr, base, carr, pm)

``Y[m, n] = Σ_{k in class m} base_k (carr_k[component index] if cstr) Π_legs W_leg[k, p_leg]``.
"""
function t3_fill_summed!(Y::AbstractMatrix{Float64}, s::T3Side, range, W::Vector{Matrix{Float64}}, cstr, base, carr, pm)
  withc = cstr !== nothing
  fill!(Y, 0.0)
  @inbounds for (n, r) in enumerate(range)
    ci = 1
    if withc
      for m in eachindex(s.legs)
        ci += cstr[s.legs[m]] * (s.pos[m, r] - 1)
      end
    end
    for k in eachindex(base)
      x = base[k]
      withc && (x *= carr[k][ci])
      for m in eachindex(s.legs)
        Wm = W[m]
        isempty(Wm) || (x *= Wm[k, s.pos[m, r]])
      end
      Y[pm[k], n] += x
    end
  end
  return Y
end

struct T3Buffers
  xr::Vector{Float64}
  xc::Vector{Float64}
  out::Vector{Float64}
end

"""
    t3_accumulate!(slice, g, s, d, sp, wv, bufs)

Adds the contribution of group `g` to slice `s` (0-based), one GEMM per momentum, the momenta distributed over the
tasks of `bufs`.
"""
function t3_accumulate!(slice::Vector{Float64}, g::T3Group, s::Int, d::T3GroupData, sp::MomSpaces, wv,
                        bufs::Vector{T3Buffers})
  neg = sp.lat.neg
  M = length(neg)
  P = length(d.base)
  nm = length(g.sources)
  nt = length(bufs)
  @sync for t in 1:nt
    Threads.@spawn begin
      local buf = bufs[t]
      for Q in t:nt:M
        local rr = g.rows.first[s*M+Q]:g.rows.first[s*M+Q+1]-1
        isempty(rr) && continue
        local qc = neg[Q]
        local cl = g.cols.first[qc]:g.cols.first[qc+1]-1
        isempty(cl) && continue
        local nr, nc = length(rr), length(cl)
        local O = reshape(view(buf.out, 1:nr*nc), nr, nc)
        if g.mside != 0
          # pieces merged per class of the factor on side mside; the other side summed per class
          local ms = g.mside
          local sm, rm, Wm = ms == 1 ? (g.rows, rr, g.Wr) : (g.cols, cl, g.Wc)
          local so, ro, Wo = ms == 1 ? (g.cols, cl, g.Wc) : (g.rows, rr, g.Wr)
          local ncl = length(g.mrep)
          local Xm = reshape(view(ms == 1 ? buf.xr : buf.xc, 1:ncl*length(rm)), ncl, length(rm))
          local Y = reshape(view(ms == 1 ? buf.xc : buf.xr, 1:ncl*length(ro)), ncl, length(ro))
          t3_fill_merged!(Xm, sm, rm, Wm, g.side == ms ? g.cstr : nothing, d.carr, g.mrep)
          t3_fill_summed!(Y, so, ro, Wo, g.side != 0 && g.side != ms ? g.cstr : nothing, d.base, d.carr, g.mpm)
          ms == 1 ? mul!(O, transpose(Xm), Y) : mul!(O, transpose(Y), Xm)
        elseif g.compress
          # pieces summed per distinct component: Y[m, .] = sum_{k in m} base_k X_other[k, .]
          local ncmp, noth = g.side == 1 ? (nr, nc) : (nc, nr)
          local Cm = reshape(view(g.side == 1 ? buf.xr : buf.xc, 1:nm*ncmp), nm, ncmp)
          local Y = reshape(view(g.side == 1 ? buf.xc : buf.xr, 1:nm*noth), nm, noth)
          t3_fill_sources!(Cm, g.side == 1 ? g.rows : g.cols, g.side == 1 ? rr : cl, g, d, sp)
          local os, orange, OW = g.side == 1 ? (g.cols, cl, g.Wc) : (g.rows, rr, g.Wr)
          fill!(Y, 0.0)
          @inbounds for (n, r) in enumerate(orange)
            for k in 1:P
              x = d.base[k]
              for a in eachindex(os.legs)
                x *= OW[a][k, os.pos[a, r]]
              end
              Y[g.pm[k], n] += x
            end
          end
          g.side == 1 ? mul!(O, transpose(Cm), Y) : mul!(O, transpose(Y), Cm)
        else
          local XR = reshape(view(buf.xr, 1:P*nr), P, nr)
          local XC = reshape(view(buf.xc, 1:P*nc), P, nc)
          t3_fill!(XR, g.rows, rr, g.Wr, g.side == 1 ? g.cstr : nothing, g.side == 2 ? nothing : d.base, d.carr)
          t3_fill!(XC, g.cols, cl, g.Wc, g.side == 2 ? g.cstr : nothing, g.side == 2 ? d.base : nothing, d.carr)
          mul!(O, transpose(XR), XC)
        end
        @inbounds for (jc, c) in enumerate(cl)
          oc = g.cols.off[c] + 1
          for (jr, r) in enumerate(rr)
            slice[g.rows.off[r]+oc] += O[jr, jc]
          end
        end
      end
    end
  end
  return slice
end

"""
    t3_dot(x3, le, ll, lt, sp, z, s, f; spin=false)

Weighted sums over slice `s` (0-based) of the slicing `z` of ``T_3 = x_3/D_3`` times the left vectors:
``(Σ T_3 l_e, Σ T_3 l_Λ, Σ T_3 l_T)``, each slot with the weight of its position. With `spin` (block aab, slices over
k) the aaa block is included through the singlet relations: ``Σ_{aab} T_3^{abc} (4/3 l^{abc} - 1/3 l^{acb} - 1/3 l^{cba})``
(``l^{acb}`` is the stored entry (i, j, a, c), whose last leg is then b).
"""
function t3_dot(x3, le, ll, lt, sp::MomSpaces, z::T3Slicing, s::Int, f::Vector{Float64}; spin=false)
  lat = sp.lat
  spin && z.leg != 3 && error("spin-adapted triples need slices over k")
  orbo, orbv, posv = sp.orbs['o'], sp.orbs['v'], sp.pos['v']
  orb(l, p) = l <= 3 ? orbo[p] : orbv[p]
  dims = [spacesize(sp, c) for c in T3SPACES]
  l1, l2, l3, l4 = z.legs
  st = z.stride
  e = l = t = 0.0
  @inbounds for ss in 1:z.w
    slot = s * z.w + ss
    slot > length(z.pos) || begin
      p0 = z.pos[slot]
      wgt = z.weight[slot]
      base = z.len * (ss - 1)
      es = ls = ts = 0.0
      for q4 in 1:dims[l4], q3 in 1:dims[l3], q2 in 1:dims[l2], q1 in 1:dims[l1]
        n = base + st[l1] * (q1 - 1) + st[l2] * (q2 - 1) + st[l3] * (q3 - 1) + st[l4] * (q4 - 1) + 1
        x = x3[n]
        x == 0 && continue
        p = (q1, q2, q3, q4)
        oq = (orb(l1, q1), orb(l2, q2), orb(l3, q3), orb(l4, q4))
        os = orb(z.leg, p0)
        # orbital of leg c: k_c = k_i + k_j + k_k - k_a - k_b
        flow = lat.zero
        for (m, lg) in enumerate(z.legs)
          flow = lat.add[flow, lg <= 3 ? oq[m] : lat.neg[oq[m]]]
        end
        flow = lat.add[flow, z.leg <= 3 ? os : lat.neg[os]]
        oc = flow
        posv[oc] == 0 && continue
        D = -f[oc] + (z.leg <= 3 ? f[os] : -f[os])
        for (m, lg) in enumerate(z.legs)
          D += lg <= 3 ? f[oq[m]] : -f[oq[m]]
        end
        t3 = x / D
        if spin
          # stored legs (i, j, a, b): entries (i, j, a, c) and (i, j, c, b)
          c = Int(posv[oc])
          nacb = base + st[1] * (q1 - 1) + st[2] * (q2 - 1) + st[4] * (q3 - 1) + st[5] * (c - 1) + 1
          ncba = base + st[1] * (q1 - 1) + st[2] * (q2 - 1) + st[4] * (c - 1) + st[5] * (q4 - 1) + 1
          es += t3 * (4 * le[n] - le[nacb] - le[ncba]) / 3
          ls += t3 * (4 * ll[n] - ll[nacb] - ll[ncba]) / 3
          ts += t3 * (4 * lt[n] - lt[nacb] - lt[ncba]) / 3
        else
          es += t3 * le[n]
          ls += t3 * ll[n]
          ts += t3 * lt[n]
        end
      end
      e += wgt * es
      l += wgt * ls
      t += wgt * ts
    end
  end
  return e, l, t
end
