"""
    KLattice(dims; t=1.0, tp=0.0, td=0.0)

Periodic Hubbard lattice with one plane-wave orbital per momentum, the orbitals sorted by band energy (ties by the
momentum label).

Hopping as in Molpro's built-in model (and `kcc_lab.py` of the Molpro repository):
- `t` between nearest neighbours along every direction with more than one site (for L = 2 both bonds join the
  same pair, ``ε = -2t \\cos k``),
- in 2D `tp` on both diagonals and `td` on the (1,1) diagonal only (triangular lattice).

The band energy is ``ε(k) = -Σ_{(v,a)} 2a \\cos(k⋅v)`` over the hopping vectors `hops`.
`add[p,q]` is the orbital with momentum ``k_p + k_q``, `neg[p]` the one with ``-k_p``.
"""
struct KLattice
  dims::Vector{Int}
  M::Int
  hops::Vector{Tuple{Vector{Int},Float64}}
  m::Vector{Vector{Int}}
  k::Vector{Vector{Float64}}
  eps::Vector{Float64}
  index::Dict{Vector{Int},Int}
  add::Matrix{Int}
  neg::Vector{Int}
  zero::Int
end

function KLattice(dims; t=1.0, tp=0.0, td=0.0)
  dims = collect(Int, dims)
  D = length(dims)
  M = prod(dims)
  hops = Tuple{Vector{Int},Float64}[]
  for d in 1:D
    if dims[d] > 1
      v = zeros(Int, D)
      v[d] = 1
      push!(hops, (v, Float64(t)))
    end
  end
  if D == 2 && tp != 0
    push!(hops, ([1, 1], Float64(tp)), ([1, -1], Float64(tp)))
  end
  if D == 2 && td != 0
    push!(hops, ([1, 1], Float64(td)))
  end
  # momentum labels in lexicographic order (last direction fastest)
  labels = [collect(reverse(Tuple(c))) .- 1 for c in vec(CartesianIndices(Tuple(reverse(dims))))]
  kvec(m) = 2π .* m ./ dims
  band(m) = -sum((2a * cos(dot(kvec(m), v)) for (v, a) in hops); init=0.0)
  e = band.(labels)
  order = sort(1:M; by=n -> (round(e[n]; digits=10) + 0.0, labels[n]))
  m = labels[order]
  index = Dict(m[p] => p for p in 1:M)
  red(x) = mod.(x, dims)
  add = [index[red(m[p] .+ m[q])] for p in 1:M, q in 1:M]
  neg = [index[red(-m[p])] for p in 1:M]
  return KLattice(dims, M, hops, m, kvec.(m), e[order], index, add, neg, index[zeros(Int, D)])
end

"""
    point_group(lat)

Orbital permutations of the lattice point group: the signed permutations of the axes that keep the dimensions and
map every hopping vector (with its amplitude) onto a hopping vector or its negative (inversion is always one). They
keep the band energy and permute the one-leg functions of every hop among themselves, so the TC Hubbard Hamiltonian,
a closed-shell reference and all amplitudes are invariant. The first permutation is the identity.
"""
function point_group(lat::KLattice)
  D = length(lat.dims)
  axes = D == 1 ? [[1]] : D == 2 ? [[1, 2], [2, 1]] : [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]]
  hops = Set(lat.hops)
  perms = Vector{Vector{Int}}()
  for p in axes, s in Iterators.product(fill((1, -1), D)...)
    g = zeros(Int, D, D)
    for r in 1:D
      g[r, p[r]] = s[r]
    end
    all(lat.dims[r] == lat.dims[p[r]] for r in 1:D) || continue
    all(((g * v, a) in hops || (-g * v, a) in hops) for (v, a) in lat.hops) || continue
    perm = [lat.index[mod.(g * lat.m[q], lat.dims)] for q in 1:lat.M]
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
