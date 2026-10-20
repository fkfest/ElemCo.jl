@testitem "khubbard_tc" tags=[:cc, :quick] begin
using ElemCo
using ElemCo.KHubbard

@testset "k-space Hubbard TC-CCD(T)_Lambda" begin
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
end
end
