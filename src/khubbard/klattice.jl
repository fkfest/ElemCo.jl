"""
    KLattice(dims; t=1.0, tp=0.0, td=0.0, twist=zeros(length(dims)))
    KLattice(cell::AbstractMatrix{<:Integer}; t=1.0, tp=0.0, td=0.0, twist=zeros(size(cell, 1)))

Periodic Hubbard lattice with one plane-wave orbital per momentum, the orbitals sorted by band energy (ties by the
momentum label).

The cluster is given by its superlattice vectors ``a_i``: ``L_d e_d`` for the rectangular lattice `dims`, or the rows
of `cell` (e.g. `[5 5; -5 5]` for the tilted 50-site cluster). With the twist ``θ`` the momenta satisfy
``a_i⋅k = 2π (m_i + θ_i)``, i.e. ``k = 2π A^{-1} (m + θ)``; for `dims`, ``k_d = 2π (m_d + θ_d)/L_d`` as Molpro's
HUBBARD_TWIST (``θ = (0, 1/2)``: periodic along x, antiperiodic along y).
The labels ``m`` are integer vectors modulo the lattice spanned by the columns of ``A``, represented in the box
``0 ≤ m_d < H_{dd}`` (`dims`) of its lower-triangular Hermite normal form ``H`` (``H = A`` for `dims`).
Every term conserves the number of particles, so the twist cancels in momentum conservation, which works on the
labels: `add[p,q]` is the orbital with label ``m_p + m_q``, `neg[p]` the one with ``-m_p`` and `zero` the one with
label 0 (physical momenta ``k_p + k_q - k_0``, ``2k_0 - k_p`` and ``k_0``).

Hopping as in Molpro's built-in model (and `kcc_lab.py` of the Molpro repository), over the hopping vectors that are
not superlattice vectors (for L = 2 both bonds join the same pair, ``ε = -2t \\cos k``):
- `t` between nearest neighbours,
- in 2D `tp` on both diagonals and `td` on the (1,1) diagonal only (triangular lattice).

The band energy is ``ε(k) = -Σ_{(v,a)} 2a \\cos(k⋅v)`` over the hopping vectors `hops`.
"""
struct KLattice
  dims::Vector{Int}
  M::Int
  cell::Matrix{Int}
  twist::Vector{Float64}
  hnf::Matrix{Int}
  hops::Vector{Tuple{Vector{Int},Float64}}
  m::Vector{Vector{Int}}
  k::Vector{Vector{Float64}}
  eps::Vector{Float64}
  index::Dict{Vector{Int},Int}
  add::Matrix{Int}
  neg::Vector{Int}
  zero::Int
end

KLattice(dims; t=1.0, tp=0.0, td=0.0, twist=zeros(length(dims))) =
  KLattice(diagm(collect(Int, dims)); t, tp, td, twist)

function KLattice(cell::AbstractMatrix{<:Integer}; t=1.0, tp=0.0, td=0.0, twist=zeros(size(cell, 1)))
  A = Matrix{Int}(cell)
  D = size(A, 1)
  size(A, 2) == D || error("cell must be square (rows: superlattice vectors)")
  theta = collect(Float64, twist)
  length(theta) == D || error("twist needs $D components")
  H = hermite_lower(A)
  dims = [H[d, d] for d in 1:D]
  M = prod(dims)
  Ainv = inv(Rational{Int}.(A))
  # hopping vectors, without the superlattice vectors (bonds of a site with itself)
  hops = Tuple{Vector{Int},Float64}[]
  for d in 1:D
    v = zeros(Int, D)
    v[d] = 1
    push!(hops, (v, Float64(t)))
  end
  if D == 2 && tp != 0
    push!(hops, ([1, 1], Float64(tp)), ([1, -1], Float64(tp)))
  end
  if D == 2 && td != 0
    push!(hops, ([1, 1], Float64(td)))
  end
  filter!(h -> !all(isinteger, transpose(Ainv) * h[1]), hops)
  # momentum labels in lexicographic order (last direction fastest)
  labels = [collect(reverse(Tuple(c))) .- 1 for c in vec(CartesianIndices(Tuple(reverse(dims))))]
  rect = isdiag(A) && all(>(0), diag(A))
  Af = Float64.(Ainv)
  kvec(m) = rect ? 2π .* (m .+ theta) ./ dims : 2π .* (Af * (m .+ theta))
  band(m) = -sum((2a * cos(dot(kvec(m), v)) for (v, a) in hops); init=0.0)
  e = band.(labels)
  order = sort(1:M; by=n -> (round(e[n]; digits=10) + 0.0, labels[n]))
  m = labels[order]
  index = Dict(m[p] => p for p in 1:M)
  add = [index[reduce_label(H, m[p] .+ m[q])] for p in 1:M, q in 1:M]
  neg = [index[reduce_label(H, -m[p])] for p in 1:M]
  return KLattice(dims, M, A, theta, H, hops, m, kvec.(m), e[order], index, add, neg, index[zeros(Int, D)])
end

"""
    hermite_lower(A)

Lower-triangular basis ``H = A U`` (``U`` unimodular, positive diagonal) of the lattice spanned by the columns of the
integer matrix `A`.
"""
function hermite_lower(A::Matrix{Int})
  H = copy(A)
  D = size(H, 1)
  for i in 1:D
    for j in i+1:D
      H[i, j] == 0 && continue
      g, x, y = gcdx(H[i, i], H[i, j])
      p, q = H[i, i] ÷ g, H[i, j] ÷ g
      ci, cj = H[:, i], H[:, j]
      H[:, i] .= x .* ci .+ y .* cj
      H[:, j] .= p .* cj .- q .* ci
    end
    H[i, i] == 0 && error("singular cell")
    H[i, i] < 0 && (H[:, i] .*= -1)
  end
  return H
end

""" the label in the box ``0 ≤ m_d < H_{dd}`` equivalent to `x` modulo the lattice of the columns of `H` """
function reduce_label(H::Matrix{Int}, x::Vector{Int})
  y = copy(x)
  for d in eachindex(y)
    q = fld(y[d], H[d, d])
    q == 0 || (y .-= q .* view(H, :, d))
  end
  return y
end

"""
    point_group(lat)

Orbital permutations of the lattice point group: the signed permutations ``g`` of the axes that map every hopping
vector (with its amplitude) onto a hopping vector or its negative and the set of momenta onto itself. On the labels
``g`` acts as ``m ↦ R m + c`` with ``R = A g A^{-1}`` and ``c = R θ - θ``, both integral for an element. The elements
keep the band energy and permute the one-leg functions of every hop among themselves, so the TC Hubbard Hamiltonian,
a closed-shell reference and all amplitudes are invariant. A twist can remove elements (θ = (0, 1/2) on a square
lattice keeps the four reflections, a general twist only the identity). The first permutation is the identity.
"""
function point_group(lat::KLattice)
  D = length(lat.dims)
  axes = D == 1 ? [[1]] : D == 2 ? [[1, 2], [2, 1]] : [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]]
  hops = Set(lat.hops)
  Ainv = inv(Rational{Int}.(lat.cell))
  perms = Vector{Vector{Int}}()
  for p in axes, s in Iterators.product(fill((1, -1), D)...)
    g = zeros(Int, D, D)
    for r in 1:D
      g[r, p[r]] = s[r]
    end
    all(((g * v, a) in hops || (-g * v, a) in hops) for (v, a) in lat.hops) || continue
    Rq = lat.cell * g * Ainv
    all(isinteger, Rq) || continue
    R = Int.(Rq)
    c = R * lat.twist .- lat.twist
    all(x -> abs(x - round(x)) < 1e-9, c) || continue
    ci = round.(Int, c)
    perm = [lat.index[reduce_label(lat.hnf, R * lat.m[q] .+ ci)] for q in 1:lat.M]
    maximum(abs.(lat.eps[perm] .- lat.eps)) < 1e-12 || error("point-group element does not keep the band energy")
    push!(perms, perm)
  end
  perms[1] == 1:lat.M || error("first point-group element is not the identity")
  return perms
end

"""
    closed_shells(lat)

Electron numbers with a closed-shell RHF determinant (a gap between the last occupied and the first virtual level).
"""
closed_shells(lat::KLattice) = [2n for n in 1:lat.M-1 if lat.eps[n+1] - lat.eps[n] > 1e-9]
