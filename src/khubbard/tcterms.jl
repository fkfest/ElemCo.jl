# Generated TC-CCD terms: reading, spin expansion, canonical spin blocks and skeletons.

const TERMS_FILE = joinpath(@__DIR__, "tc_ccd_terms.txt")

struct BareFactor
  name::String
  pattern::String   # 'o'/'v' per index for the Hamiltonian factors h, g, w; empty for amplitudes
  letters::String
end

struct BareTerm
  coef::Float64
  factors::Vector{BareFactor}
  out::String
end

"""
    read_terms(file=TERMS_FILE)

Spin-orbital terms per kind (written by `export_tc_terms.py` of the Molpro repository, utilities/hubbard).
"""
function read_terms(file=TERMS_FILE)
  kinds = Dict{String,Vector{BareTerm}}()
  counts = Dict{String,Int}()
  cur = BareTerm[]
  for line in eachline(file)
    (isempty(line) || startswith(line, "#")) && continue
    w = split(line)
    if w[1] == "kind"
      cur = BareTerm[]
      kinds[String(w[2])] = cur
      counts[String(w[2])] = parse(Int, w[3])
      continue
    end
    nf = parse(Int, w[2])
    fs = [BareFactor(String(w[3k]), w[3k+1] == "-" ? "" : String(w[3k+1]), String(w[3k+2])) for k in 1:nf]
    push!(cur, BareTerm(parse(Float64, w[1]), fs, w[3nf+3] == "-" ? "" : String(w[3nf+3])))
  end
  for (k, n) in counts
    length(kinds[k]) == n || error("$file: kind $k has $(length(kinds[k])) terms instead of $n")
  end
  return kinds
end

struct SpinFactor
  name::String
  pattern::String
  spins::Vector{Int8}
  letters::String
end

struct SpinTerm
  coef::Float64
  factors::Vector{SpinFactor}
  out::String
  outspin::Vector{Int8}
end

# allowed spins of the Hamiltonian factors (h[p,q], g[p,q,r,s] for a+p a+q a_s a_r, w[p,q,r,s,t,u] for
# a+p a+q a+r a_u a_t a_s; U only in g (up, dn, up, dn)); s[k,l,c,d]: spin-free direct integral of TC-DCD
# (spin(k) = spin(c), spin(l) = spin(d), the same value in every spin block); amplitudes and outputs conserve spin
const HAMRULES = Dict("h" => (Int8[0, 0], Int8[1, 1]), "g" => (Int8[0, 1, 0, 1], Int8[1, 0, 1, 0]),
                      "w" => (Int8[0, 1, 1, 0, 1, 1], Int8[1, 0, 0, 1, 0, 0]),
                      "s" => (Int8[0, 0, 0, 0], Int8[0, 1, 0, 1], Int8[1, 0, 1, 0], Int8[1, 1, 1, 1]))
ishamiltonian(name::AbstractString) = haskey(HAMRULES, name)

function spin_conserving(s)
  n = length(s) ÷ 2
  return count(==(1), view(s, 1:n)) == count(==(1), view(s, n+1:2n))
end

"""
    spin_expand(terms)

All spin cases of the spin-orbital terms (as `spin_expand` of `kcc_tcm.py`).
"""
function spin_expand(terms::Vector{BareTerm})
  res = SpinTerm[]
  for t in terms
    h = only(filter(f -> ishamiltonian(f.name), t.factors))
    letters = unique(vcat(collect(t.out), [c for f in t.factors for c in f.letters]))
    free = [c for c in letters if c ∉ h.letters]
    spin = Dict{Char,Int8}()
    for rule in HAMRULES[h.name]
      empty!(spin)
      ok = true
      for (c, s) in zip(h.letters, rule)
        if get(spin, c, s) != s
          ok = false
          break
        end
        spin[c] = s
      end
      ok || continue
      for mask in 0:(1<<length(free))-1
        for (n, c) in enumerate(free)
          spin[c] = Int8((mask >> (n - 1)) & 1)
        end
        all(f -> ishamiltonian(f.name) || spin_conserving([spin[c] for c in f.letters]), t.factors) || continue
        isempty(t.out) || spin_conserving([spin[c] for c in t.out]) || continue
        push!(res, SpinTerm(t.coef, [SpinFactor(f.name, f.pattern, [spin[c] for c in f.letters], f.letters) for f in t.factors],
                            t.out, [spin[c] for c in t.out]))
      end
    end
  end
  return res
end

canonical_blocks(n) = n == 4 ? BLOCKS2 : n == 6 ? BLOCKS3 : n == 2 ? ((0, 0),) : ((),)

function permutation_sign(p)
  inv = 0
  for a in eachindex(p), b in a+1:length(p)
    inv += p[a] > p[b]
  end
  return isodd(inv) ? -1 : 1
end

"""
    canonical_amplitude(spins, letters)

Canonical spin block of an amplitude factor (occupied and virtual spins sorted, spin flip if needed): block number,
the letters in the order of the block's legs, and the sign of the permutation.
"""
function canonical_amplitude(spins::Vector{Int8}, letters::AbstractString)
  n = length(spins) ÷ 2
  lo, lv = collect(letters[1:n]), collect(letters[n+1:2n])
  for flip in (false, true)
    s = flip ? Int8(1) .- spins : spins
    po = sortperm(s[1:n]; alg=MergeSort)
    pv = sortperm(s[n+1:2n]; alg=MergeSort)
    b = findfirst(==(Tuple(vcat(s[1:n][po], s[n+1:2n][pv]))), canonical_blocks(2n))
    b === nothing || return b, vcat(lo[po], lv[pv]), permutation_sign(po) * permutation_sign(pv)
  end
  error("no canonical block for spins $spins")
end

""" amplitude factor of a skeleton: name, canonical block, skeleton letter of every leg of the block """
struct AmpRef
  name::Symbol
  block::Int
  legs::Vector{Int}
end

"""
Hamiltonian factor of one term of a skeleton: coefficient (term coefficient times the canonicalisation signs),
'h'/'g'/'w', whether it carries U (g with spins up, dn, up, dn), and the skeleton letter of every index (letters
traced inside the factor are negative, the same for both indices of a pair).
"""
struct HamRef
  coef::Float64
  name::Char
  isU::Bool
  legs::Vector{Int}
end

"""
Terms with the same amplitude network (output letters 1:nout, amplitudes with their legs) and different Hamiltonian
factors; this merges the normal-ordering pieces of the bare Hamiltonian automatically.
"""
struct Skeleton
  nout::Int
  outblock::Int
  amps::Vector{AmpRef}
  hams::Vector{HamRef}
end

function permutations_of(n)
  n == 0 && return [Int[]]
  return [vcat(p[1:k-1], n, p[k:end]) for p in permutations_of(n - 1) for k in 1:n]
end

"""
    skeletons(sterms; fold=false)

Skeletons of the spin terms, amplitude factors in their canonical blocks. The output:
- default: only terms whose output is a canonical block (residual-like kinds, computed for the canonical blocks);
- `fold=true`: every output block mapped onto its canonical block like an amplitude factor (letters permuted, sign).
  This is for gradients with respect to an amplitude: the full spin-orbital dot product with the amplitude is then
  the plain dot product of the canonical blocks.
"""
function skeletons(sterms::Vector{SpinTerm}; fold=false)
  dict = Dict{Any,Skeleton}()
  order = Any[]
  for t in sterms
    if fold
      ob, out, osign = canonical_amplitude(t.outspin, t.out)
    else
      ob = findfirst(==(Tuple(t.outspin)), canonical_blocks(length(t.outspin)))
      ob === nothing && continue
      out, osign = collect(t.out), 1
    end
    hf = only(filter(f -> ishamiltonian(f.name), t.factors))
    amps = [(Symbol(f.name), canonical_amplitude(f.spins, f.letters)...) for f in t.factors if !ishamiltonian(f.name)]
    sign = osign * prod((a[4] for a in amps); init=1)
    best = nothing
    for perm in permutations_of(length(amps))
      ren = Dict{Char,Int}(c => n for (n, c) in enumerate(out))
      key = Tuple{Symbol,Int,Vector{Int}}[]
      for k in perm
        legs = Int[]
        for c in amps[k][3]
          haskey(ren, c) || (ren[c] = length(ren) + 1)
          push!(legs, ren[c])
        end
        push!(key, (amps[k][1], amps[k][2], legs))
      end
      if best === nothing || isless(key, best[1])
        best = (key, ren)
      end
    end
    key, ren = best
    traced = Dict{Char,Int}()
    hl = Int[]
    for (n, c) in enumerate(hf.letters)
      if count(==(c), hf.letters) == 2
        hf.pattern[n] == 'o' || error("traced Hamiltonian index not occupied")
        haskey(traced, c) || (traced[c] = -(length(traced) + 1))
        push!(hl, traced[c])
      else
        push!(hl, ren[c])
      end
    end
    k = (ob, key)
    if !haskey(dict, k)
      dict[k] = Skeleton(length(t.out), ob, [AmpRef(a...) for a in key], HamRef[])
      push!(order, k)
    end
    push!(dict[k].hams, HamRef(t.coef * sign, hf.name[1], hf.name == "g" && hf.spins == Int8[0, 1, 0, 1], hl))
  end
  return [dict[k] for k in order]
end

const SKELETONS = Dict{Symbol,Vector{Skeleton}}()

# gradients with respect to t3 (left triples vector): output blocks folded onto the canonical ones
const FOLD_KINDS = (:l3e, :l3d)

"""
    tc_skeletons()

Skeletons of all kinds of the term file (computed once per session, the kinds on the Julia threads).
"""
function tc_skeletons()
  if isempty(SKELETONS)
    kinds = collect(read_terms())
    res = Vector{Vector{Skeleton}}(undef, length(kinds))
    Threads.@threads :dynamic for n in eachindex(kinds)
      k, terms = kinds[n]
      res[n] = skeletons(spin_expand(terms); fold=Symbol(k) in FOLD_KINDS)
    end
    for (n, (k, _)) in enumerate(kinds)
      SKELETONS[Symbol(k)] = res[n]
    end
  end
  return SKELETONS
end
