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
    closed_shells(lat)

Electron numbers with a closed-shell RHF determinant (a gap between the last occupied and the first virtual level).
"""
closed_shells(lat::KLattice) = [2n for n in 1:lat.M-1 if lat.eps[n+1] - lat.eps[n] > 1e-9]
