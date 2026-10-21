"""
    MomSpaces(lat, nocc)

Occupied (the first `nocc` orbitals, 'o') and virtual ('v') spaces: the orbitals of each space and the position of
every orbital in it (0 if it is not in the space).
"""
struct MomSpaces
  lat::KLattice
  nocc::Int
  orbs::Dict{Char,Vector{Int}}
  pos::Dict{Char,Vector{Int32}}
end

function MomSpaces(lat::KLattice, nocc::Int)
  orbs = Dict('o' => collect(1:nocc), 'v' => collect(nocc+1:lat.M))
  pos = Dict{Char,Vector{Int32}}()
  for (s, o) in orbs
    p = zeros(Int32, lat.M)
    p[o] .= 1:length(o)
    pos[s] = p
  end
  return MomSpaces(lat, nocc, orbs, pos)
end

spacesize(sp::MomSpaces, s::Char) = length(sp.orbs[s])

"""
    orbit_reps(sp, space, perms)

Orbits of the positions of a space ('o' or 'v') under orbital permutations (a group that keeps the space): the
representative (lowest position) of every orbit and the orbit sizes.
"""
function orbit_reps(sp::MomSpaces, space::Char, perms::Vector{Vector{Int}})
  n = spacesize(sp, space)
  seen = falses(n)
  reps, sizes = Int[], Float64[]
  for p in 1:n
    seen[p] && continue
    orbit = unique(Int(sp.pos[space][P[sp.orbs[space][p]]]) for P in perms)
    0 in orbit && error("the permutations do not keep the space '$space'")
    seen[orbit] .= true
    push!(reps, p)
    push!(sizes, length(orbit))
  end
  return reps, sizes
end

"""
    MTLayout(sp, spaces, dirs)

Storage of a momentum-conserving tensor with legs in `spaces` ('o'/'v' per leg) and directions `dirs`
(``Σ_l dir_l k_l = 0``): a dense array over all legs but the last. The last leg follows from conservation;
`lastpos` holds its position in its space for every stored entry (0: the orbital is not in the space, and the entry
is absent). Flipping all directions gives the same layout. A tensor without legs is a 0-dimensional array.
"""
struct MTLayout
  spaces::String
  dims::Vector{Int}
  lastpos::Array{Int32}
end

function MTLayout(sp::MomSpaces, spaces::AbstractString, dirs)
  lat = sp.lat
  n = length(spaces)
  dims = [spacesize(sp, c) for c in spaces]
  n == 0 && return MTLayout(String(spaces), dims, fill(Int32(1)))
  @assert n >= 2
  lastpos = zeros(Int32, dims[1:n-1]...)
  for I in CartesianIndices(lastpos)
    flow = lat.zero
    for l in 1:n-1
      orb = sp.orbs[spaces[l]][I[l]]
      flow = lat.add[flow, dirs[l] > 0 ? orb : lat.neg[orb]]
    end
    last = dirs[n] > 0 ? lat.neg[flow] : flow
    lastpos[I] = sp.pos[spaces[n]][last]
  end
  return MTLayout(String(spaces), dims, lastpos)
end

""" zero data array of a layout """
newdata(L::MTLayout) = isempty(L.dims) ? fill(0.0) : zeros(L.dims[1:end-1]...)

"""
    mt_from_func(sp, L, func)

Data array of a layout with the values `func(orbitals)` (orbital of every leg) on the present entries.
"""
function mt_from_func(sp::MomSpaces, L::MTLayout, func)
  A = newdata(L)
  n = length(L.dims)
  for I in CartesianIndices(A)
    p = L.lastpos[I]
    p == 0 && continue
    orbs = ntuple(l -> l < n ? sp.orbs[L.spaces[l]][I[l]] : sp.orbs[L.spaces[n]][p], n)
    A[I] = func(orbs)
  end
  return A
end

""" full array over all legs (zeros where momentum is not conserved) """
function to_dense(L::MTLayout, A::AbstractArray)
  isempty(L.dims) && return copy(A)
  D = zeros(L.dims...)
  for I in CartesianIndices(A)
    p = L.lastpos[I]
    p == 0 && continue
    D[Tuple(I)..., p] = A[I]
  end
  return D
end

""" layout data of a full array (entries that do not conserve momentum are dropped) """
function from_dense(L::MTLayout, D::AbstractArray)
  A = newdata(L)
  for I in CartesianIndices(A)
    p = L.lastpos[I]
    p == 0 && continue
    A[I] = D[Tuple(I)..., p]
  end
  return A
end

# Canonical spin blocks of a closed-shell singlet (antisymmetry and spin-flip symmetry): doubles αα and αβ
# (i α, j β, a α, b β), triples ααα and ααβ. MULT2 counts the spin-orbital doubles blocks with the same dot
# products as a canonical block (αα, ββ; the four mixed blocks).
const BLOCKS2 = ((0, 0, 0, 0), (0, 1, 0, 1))
const BLOCKS3 = ((0, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 1))
const MULT2 = (2.0, 4.0)

""" dot product of two doubles block sets as in the full spin-orbital space """
blockdot(X, Y) = sum(MULT2[b] * dot(X[b], Y[b]) for b in 1:2)

""" linear combination ``Σ_k c_k X_k`` of block sets """
function blocklin(pairs...)
  out = [zero(pairs[1][2][b]) for b in 1:length(pairs[1][2])]
  for (c, X) in pairs, b in eachindex(out)
    out[b] .+= c .* X[b]
  end
  return out
end

""" block set as a vector scaled with the square roots of the multiplicities (Euclidean = full-space dot) """
function scaledvec(X)
  return vcat((sqrt(MULT2[b]) .* vec(X[b]) for b in 1:2)...)
end

""" inverse of scaledvec """
function unscaledvec(v::AbstractVector, shape)
  n = prod(shape)
  return [reshape(v[(b-1)*n+1:b*n] ./ sqrt(MULT2[b]), shape) for b in 1:2]
end

"""
    DoublesSymmetry(L2)

Index maps of a doubles layout (i, j, a; b from conservation) for the permutations i↔j, a↔b and both: the linear
index of the permuted entry for every stored entry (0 for absent entries). The canonical blocks store more than the
physical amplitudes: αα is antisymmetric in (i, j) and in (a, b), and αβ satisfies ``X_{ij}^{ab} = X_{ji}^{ba}``
(spin flip); the equations act on the physical part only.
"""
struct DoublesSymmetry
  ij::Vector{Int}
  ab::Vector{Int}
  ijab::Vector{Int}
end

function DoublesSymmetry(L::MTLayout)
  lp = L.lastpos
  lin = LinearIndices(lp)
  ij, ab, ijab = zeros(Int, length(lp)), zeros(Int, length(lp)), zeros(Int, length(lp))
  for I in CartesianIndices(lp)
    b = lp[I]
    b == 0 && continue
    i, j, a = Tuple(I)
    n = lin[I]
    ij[n], ab[n], ijab[n] = lin[j, i, a], lin[i, j, b], lin[j, i, b]
    lp[i, j, b] == a || error("doubles layout not symmetric under a <-> b")
  end
  return DoublesSymmetry(ij, ab, ijab)
end

"""
    physical(X, S)

Projection of doubles blocks `[αα, αβ]` onto the physical amplitudes (orthogonal in every block).
"""
function physical(X, S::DoublesSymmetry)
  Y = [zero(X[1]), zero(X[2])]
  @inbounds for n in eachindex(S.ij)
    S.ij[n] == 0 && continue
    Y[1][n] = 0.25 * (X[1][n] - X[1][S.ij[n]] - X[1][S.ab[n]] + X[1][S.ijab[n]])
    Y[2][n] = 0.5 * (X[2][n] + X[2][S.ijab[n]])
  end
  return Y
end

"""
    singlet(X, S)

Closed-shell singlet doubles from the αβ block: ``X_{αα} = X_{αβ} - P_{ij} X_{αβ}`` (with the spin-flip projection of
the αβ block, see [`physical`](@ref)).
"""
function singlet(X, S::DoublesSymmetry)
  Y = [zero(X[1]), zero(X[2])]
  @inbounds for n in eachindex(S.ij)
    S.ij[n] == 0 && continue
    Y[2][n] = 0.5 * (X[2][n] + X[2][S.ijab[n]])
  end
  @inbounds for n in eachindex(S.ij)
    S.ij[n] == 0 && continue
    Y[1][n] = Y[2][n] - Y[2][S.ij[n]]
  end
  return Y
end

"""
    SymTable(L, sp, perms)

Point-group orbits of the stored entries of a doubles layout (legs i, j, a; b from conservation): the image of every
entry under every permutation (`img[g][n]`, linear indices), one representative per orbit (`reps`) and the
representative of every entry (`repof`, 0 for absent entries).
"""
struct SymTable
  img::Vector{Vector{Int}}
  reps::Vector{CartesianIndex{3}}
  repof::Vector{Int}
end

function SymTable(L::MTLayout, sp::MomSpaces, perms::Vector{Vector{Int}})
  lp = L.lastpos
  lin = LinearIndices(lp)
  oo, ov = sp.orbs['o'], sp.orbs['v']
  po, pv = sp.pos['o'], sp.pos['v']
  img = [zeros(Int, length(lp)) for _ in perms]
  for (g, P) in enumerate(perms), I in CartesianIndices(lp)
    lp[I] == 0 && continue
    i, j, a = Tuple(I)
    J = (Int(po[P[oo[i]]]), Int(po[P[oo[j]]]), Int(pv[P[ov[a]]]))
    lp[J...] == pv[P[ov[lp[I]]]] || error("point group does not map the doubles layout onto itself")
    img[g][lin[I]] = lin[J...]
  end
  repof = zeros(Int, length(lp))
  reps = CartesianIndex{3}[]
  ci = CartesianIndices(lp)
  for n in eachindex(repof)
    lp[n] == 0 && continue
    r = minimum(img[g][n] for g in eachindex(perms))
    repof[n] = r
    r == n && push!(reps, ci[n])
  end
  return SymTable(img, reps, repof)
end

""" average over the point group of every block (symmetric doubles) """
function symmetrize(X, T::SymTable)
  G = length(T.img)
  return [begin
            Y = zero(B)
            @inbounds for n in eachindex(B)
              T.repof[n] == 0 && continue
              acc = 0.0
              for g in 1:G
                acc += B[T.img[g][n]]
              end
              Y[n] = acc / G
            end
            Y
          end for B in X]
end

""" the values on the representatives copied onto their orbits (in place) """
function fill_orbits!(X, T::SymTable)
  for B in X
    @inbounds for n in eachindex(B)
      r = T.repof[n]
      (r == 0 || r == n) && continue
      B[n] = B[r]
    end
  end
  return X
end
