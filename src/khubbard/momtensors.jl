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
