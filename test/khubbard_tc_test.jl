@testitem "khubbard_tc" tags=[:cc, :quick] begin
using ElemCo
using ElemCo.KHubbard

@testset "k-space Hubbard TC-CCD(T)_Lambda and TC-DCD(T)_Lambda" begin
# 3x4 lattice, 10 electrons, U = 4, J at the TC-CCD optimum. References: Molpro's TC-CCD energy and the
# determinant-space triples (Molpro repository, utilities/hubbard/data/tc_pert_triples_2026-10-20).
epsilon = 1.e-9
J = -0.541472321406328
ETCCCD_test = -13.714766794886733
E3_test = -0.00552605544754626
dELambda_test = -0.05199534921653641
dET2_test = -0.00793298949231494

lat = KLattice((3, 4))
tc = TCHubbardCC(lat, 10, 4.0, J)
t2, info = solve_tcccd(tc; verbose=false)
@test info.converged
@test abs(tc_energy(tc, t2) - ETCCCD_test) < epsilon
l2, linfo = solve_lambda(tc, t2)
@test linfo.converged
res = tc_triples(tc, t2, l2)
@test abs(res.E3 - E3_test) < epsilon
@test abs(res.dE_Lambda - dELambda_test) < epsilon
@test abs(res.dE_T2 - dET2_test) < epsilon

# the plain paths (no point group, no spin adaptation, no merged pieces) give the same numbers
tcp = TCHubbardCC(lat, 10, 4.0, J; symmetry=false, spinadapt=false)
t2p, infop = solve_tcccd(tcp; verbose=false)
@test infop.converged
@test abs(tc_energy(tcp, t2p) - ETCCCD_test) < epsilon
l2p, _ = solve_lambda(tcp, t2p)
resp = tc_triples(tcp, t2p, l2p; merge=false)
@test abs(resp.E3 - E3_test) < epsilon
@test abs(resp.dE_Lambda - dELambda_test) < epsilon
@test abs(resp.dE_T2 - dET2_test) < epsilon

# TC-DCD (Molpro ugjkdcd with SPINADAPT=2: -13.736149313993) and TC-DCD(T)_Lambda; references from the dense
# and momentum-blocked Python versions (utilities/hubbard/kcc_tcd.py, kcc_tcm.py)
ETCDCD_test = -13.736149313994103
E3d_test = -0.005563320889892655
dELambdad_test = -0.05369253467989478
dET2d_test = -0.007964578298193616
tcd = TCHubbardCC(lat, 10, 4.0, J; method=:dcd)
t2d, infod = solve_tcccd(tcd; verbose=false)
@test infod.converged
@test abs(tc_energy(tcd, t2d) - ETCDCD_test) < epsilon
l2d, linfod = solve_lambda(tcd, t2d)
@test linfod.converged
resd = tc_triples(tcd, t2d, l2d)
@test abs(resd.E3 - E3d_test) < epsilon
@test abs(resd.dE_Lambda - dELambdad_test) < epsilon
@test abs(resd.dE_T2 - dET2d_test) < epsilon
end
end

@testitem "khubbard_lattices" tags=[:cc, :quick] begin
using ElemCo
using ElemCo.KHubbard

@testset "k-space Hubbard: twisted and tilted lattices, J_opt" begin
# lattices: a diagonal cell is the rectangular lattice; the twist (0, 1/2) keeps four of the eight reflections
lat = KLattice((3, 4))
@test all(getfield(KLattice([3 0; 0 4]), f) == getfield(lat, f) for f in fieldnames(KLattice))
lata = KLattice((4, 4); twist=(0, 0.5))
@test 16 in KHubbard.closed_shells(lata)
@test length(KHubbard.point_group(lata)) == 4
t18 = KLattice([3 3; -3 3])          # tilted 18-site cluster
@test t18.M == 18
@test length(KHubbard.point_group(t18)) == 8
@test [10, 18] ⊆ KHubbard.closed_shells(t18)

# J_opt of the reference determinant and its TC energy: Molpro's HUBBARD_JOPT (rectangular lattices, twist) and
# PRB 99, 075119, Table VI (tilted clusters, 5 decimals, per site)
@test abs(tc_jopt(lat, 10, 4.0) - (-0.541472321406328)) < 1e-10
@test abs(tc_jopt(KLattice((3, 4); td=1.0), 14, 4.0) - (-0.4812540751)) < 1e-9
lat6 = KLattice((6, 6))
@test abs(tc_jopt(lat6, 26, 4.0) - (-0.5301127452)) < 1e-9
@test abs(tc_reference_energy(lat6, 26, 4.0, -0.5301127452) - (-41.5478135417)) < 1e-8
lat6t = KLattice((6, 6); twist=(0, 0.5))
J6 = tc_jopt(lat6t, 24, 4.0)
@test abs(J6 - (-0.5356960484)) < 1e-9
@test abs(tc_reference_energy(lat6t, 24, 4.0, J6) - (-40.8237130886)) < 1e-8
for (latt, n, U, Jr, er) in ((t18, 18, 2.0, -0.27053, -1.31697), (t18, 18, 4.0, -0.52345, -0.92697),
                             (KLattice([5 5; -5 5]), 50, 4.0, -0.54600, -0.82601))
  J = tc_jopt(latt, n, U)
  @test abs(J - Jr) < 1e-5
  @test abs(tc_reference_energy(latt, n, U, J) / latt.M - er) < 1e-5
end

# TC-CCD(T)_Lambda with a general twist (no point group left) and on the tilted 18-site cluster. References:
# Molpro ugjkccd with hubbard_twist='0.1,0.2', hubbard_jopt=1 (E = -13.124979700531) and kcc_tcm.py (Molpro
# repository, utilities/hubbard/elemco_crosscheck.py, cases 3x4n10tw and t18n10)
epsilon = 1.e-9
for (latt, n, Jr, Er, E3r, dELr, dET2r) in (
    (KLattice((3, 4); twist=(0.1, 0.2)), 10, -0.5611054359910543, -13.124979700530089, -0.006903454966321783,
     -0.055733842076771616, -0.01095734625625704),
    (t18, 10, -0.5260930958967791, -20.305763342649275, -0.005060749390002112, -0.03742717028339461,
     -0.010710722226173537))
  J = tc_jopt(latt, n, 4.0)
  @test abs(J - Jr) < 1e-10
  tc = TCHubbardCC(latt, n, 4.0, J)
  @test abs(sum(tc_residual(tc, KHubbard.zero_doubles(tc))[2])) < 1e-10   # at J_opt the αβ doubles residual sums to 0
  @test abs(tc.eref - tc_reference_energy(latt, n, 4.0, J)) < 1e-10
  t2, info = solve_tcccd(tc; verbose=false)
  @test info.converged
  @test abs(tc_energy(tc, t2) - Er) < epsilon
  l2, _ = solve_lambda(tc, t2)
  res = tc_triples(tc, t2, l2)
  @test abs(res.E3 - E3r) < epsilon
  @test abs(res.dE_Lambda - dELr) < epsilon
  @test abs(res.dE_T2 - dET2r) < epsilon
end
end
end
