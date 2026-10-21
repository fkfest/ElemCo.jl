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
