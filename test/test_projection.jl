using Test
using TensorKit: @tensor
using VectorInterface: inner, add, scale
include("setup_models.jl")

# hand-coded one- and two-site projections of the original TaSK implementation, used as reference
function reference_projection(op, gs, pos)
    if numin(op) == 1
        @tensor ϕ[-1 -2; -3] := gs.AC[pos][-1 1; -3] * op[-2; 1]
        return ϕ, nothing, inner(gs.AC[pos], ϕ)
    end
    @tensor T[-1 -2 -3; -4] := gs.AC[pos][-1 -2; 1] * gs.AR[pos + 1][1 -3; -4]
    @tensor T_op[-1 -2 -3; -4] := T[-1 1 2; -4] * op[-2 -3; 1 2]
    @tensor ϕ_dir[-1 -2; -3] := T_op[-1 -2 1; 2] * conj(gs.AR[pos + 1][-3 1; 2])
    @tensor ϕ_car[-1 -2; -3] := conj(gs.AL[pos][1 2; -1]) * T_op[1 2 -2; -3]
    return ϕ_dir, ϕ_car, inner(gs.AC[pos], ϕ_dir)
end

@testset "local MPO projection" begin
    H, gs, = finite_heisenberg(Trivial)
    Sz = S_z(ComplexF64, Trivial)
    SS = S_exchange(ComplexF64, Trivial)

    @testset "matches hand-coded reference ($(numin(op))-site, site $s)" for (op, s) in ((Sz, 3), (SS, 3), (SS, 5))
        Φs, ev = MPSKitTaSK._local_op_projection(local_mpo(op), gs, s)
        ϕ_dir, ϕ_car, ev_ref = reference_projection(op, gs, s)
        @test Φs[1] ≈ MPSKitTaSK._with_util(ϕ_dir, Φs[1]) atol = 1.0e-12
        isnothing(ϕ_car) || @test Φs[2] ≈ MPSKitTaSK._with_util(ϕ_car, Φs[2]) atol = 1.0e-12
        @test ev ≈ ev_ref atol = 1.0e-12
        @test ev ≈ expectation_value(gs, Tuple(s:(s + numin(op) - 1)) => op) atol = 1.0e-12
    end

    @testset "three-site operator" begin
        O3 = SS ⊗ id(ℂ^2)
        Φs, ev = MPSKitTaSK._local_op_projection(local_mpo(O3), gs, 2)
        @test length(Φs) == 3
        @test ev ≈ expectation_value(gs, (2, 3, 4) => O3) atol = 1.0e-12
        _, b0, expval = project_tangent(O3, 2, gs)
        @test b0 > 0
        @test expval ≈ ev atol = 1.0e-12
    end

    @testset "single-site norm" begin
        # a one-site operator acting on the orthogonality centre lies entirely in the tangent space
        S, mult = spin_probe(SU2Irrep; spin = 1 // 2)
        _, b0, = project_tangent(S, 3, finite_heisenberg(SU2Irrep)[2])
        @test b0^2 ≈ 3 / 4
        _, b0z, = project_tangent(Sz, 3, gs)
        @test b0z^2 ≈ 1 / 4
    end
end

@testset "momentum interface" begin
    H, gs, = finite_heisenberg(SU2Irrep)
    S, = spin_probe(SU2Irrep; spin = 1 // 2)
    L = length(gs)
    k = 2π * 2 / L
    b0s = [
        project_tangent(S, gs, k)[2], project_tangent(S, gs; k)[2], project_tangent(S, gs; momentum = k)[2],
        project_tangent(S, gs; amplitudes = [cis(k * j) / sqrt(L) for j in 1:L])[2],
    ]
    @test all(≈(b0s[1]), b0s)
    @test project_tangent(S, gs, k; site = 2)[2] ≈ project_tangent(S, 2, gs)[2]
    @test project_tangent(S, gs)[2] ≈ project_tangent(S, cld(L, 2), gs)[2]
    @test project_tangent(S, gs, 0.0)[2] < 1.0e-8   # the total spin annihilates the singlet
    @test_throws ArgumentError project_tangent(S, gs, 0.3)
    @test_throws ArgumentError project_tangent(H, gs, π / 2)

    # the static structure factor is symmetric under k → 2π - k
    S_k = [project_tangent(S, gs, 2π * n / L)[2] for n in 1:(L - 1)]
    @test S_k ≈ reverse(S_k)
end

@testset "projection of MPOs and argument checks" begin
    H, gs, = finite_heisenberg(Trivial)
    L = length(gs)
    Sz = S_z(ComplexF64, Trivial)

    # H|gs⟩ = E₀|gs⟩ has no component orthogonal to |gs⟩
    _, b0, ev = project_tangent(H, gs)
    @test ev ≈ expectation_value(gs, H) atol = 1.0e-8
    @test b0 < 1.0e-4
    @test project_tangent(H, gs, 2π)[3] ≈ ev

    @test_throws BoundsError project_tangent(Sz, L + 1, gs)
    @test_throws BoundsError project_tangent(Sz, gs, 2π / L; site = 0)
    @test_throws ArgumentError project_tangent(Sz, gs, 1.0)

    # the projection is linear in the amplitudes
    amps = ComplexF64[0.3, 0, -0.5im, 0, 0, 0.2]
    qp, b0, = project_tangent(Sz, gs; amplitudes = amps)
    ref = nothing
    for s in findall(!iszero, amps)
        qp_s, b0_s, = project_tangent(Sz, s, gs)
        term = scale(qp_s, amps[s] * b0_s)
        ref = isnothing(ref) ? term : add(ref, term)
    end
    @test norm(scale(qp, b0) - ref) < 1.0e-10

    # all-nothing ops and all-zero amplitudes clear a non-zero qp (isnothing(ℓ0) branch)
    qp_nil, ev_nil = project_tangent!(copy(qp), fill(nothing, L), gs)
    @test iszero(norm(qp_nil))
    @test iszero(ev_nil)
    qp_zero, ev_zero = project_tangent!(copy(qp), fill(Sz, L), gs; amplitudes = zeros(L))
    @test iszero(norm(qp_zero))
    @test iszero(ev_zero)
end

@testset "local operators with fermionic sectors" begin
    L = 4
    H2 = hubbard_model(ComplexF64, Trivial, Trivial, FiniteChain(2); t = 1.0, U = 1.0, mu = 0.0)
    P = physicalspace(H2, 1)
    @test sectortype(P) === FermionParity
    hop = convert(TensorMap, H2)
    n_op = id(P)
    # full-rank bond dimensions: the one-site tangent space is then the full (parity-even) Hilbert space,
    # so the projection of O|gs⟩ is exact and b0² = ⟨O†O⟩ - |⟨O⟩|²
    gs = FiniteMPS(rand, ComplexF64, L, P, Vect[FermionParity](0 => 8, 1 => 8))
    normalize!(gs)
    @testset "$(numin(op))-site operator at site $s" for (op, ops) in ((hop, (1, 2, 3)), (hop ⊗ n_op, (1, 2)), (n_op ⊗ hop, (1, 2))), s in ops
        sites = Tuple(s:(s + numin(op) - 1))
        qp, b0, ev = project_tangent(op, s, gs)
        ev_ref = expectation_value(gs, sites => op)
        @test ev ≈ ev_ref atol = 1.0e-10
        @test b0^2 ≈ real(expectation_value(gs, sites => op' * op)) - abs2(ev_ref) atol = 1.0e-10
        @test norm(qp) ≈ 1 atol = 1.0e-10
    end
end

@testset "charged fermionic operators" begin
    # spinless fermions: the odd-parity operators c⁺, c carry a fermionic auxiliary leg, so the projection
    # has to braid it correctly past the physical legs. For a full-rank state the projection is exact:
    # b0²(c⁺ₛ) = ⟨c c⁺⟩ = 1 - ⟨nₛ⟩ and b0²(cₛ) = ⟨nₛ⟩.
    L = 4
    n_op = c_number(ComplexF64)
    P = space(n_op, 1)
    gs = FiniteMPS(rand, ComplexF64, L, P, Vect[fℤ₂](0 => 8, 1 => 8))
    normalize!(gs)
    ncd(s) = real(expectation_value(gs, s => n_op))
    Wp = insertleftunit(c_plus(ComplexF64), 1)
    Wm = insertleftunit(c_min(ComplexF64), 1)
    Wn = insertleftunit(insertrightunit(n_op, 2), 1)

    @testset "single-site c⁺, c at site $s" for s in 1:L
        qp_p, b_p, ev_p = project_tangent(LocalMPO([Wp]), s, gs)
        qp_m, b_m, ev_m = project_tangent(LocalMPO([Wm]), s, gs)
        @test b_p^2 ≈ 1 - ncd(s) atol = 1.0e-10
        @test b_m^2 ≈ ncd(s) atol = 1.0e-10
        @test b_p^2 + b_m^2 ≈ 1 atol = 1.0e-10     # canonical anticommutation relation
        @test abs(ev_p) < 1.0e-12 && abs(ev_m) < 1.0e-12
        @test norm(qp_p) ≈ 1 atol = 1.0e-10
        @test norm(qp_m) ≈ 1 atol = 1.0e-10
    end

    @testset "two-site nₛ c⁺ₛ₊₁ at site $s" for s in 1:(L - 1)
        _, b0, ev = project_tangent(LocalMPO([Wn, Wp]), s, gs)
        nn = real(expectation_value(gs, (s, s + 1) => n_op ⊗ n_op))
        @test b0^2 ≈ ncd(s) - nn atol = 1.0e-10
        @test abs(ev) < 1.0e-12
    end
end

@testset "momentum projection of fermionic operators" begin
    L = 4
    H2 = hubbard_model(ComplexF64, Trivial, Trivial, FiniteChain(2); t = 1.0, U = 1.0, mu = 0.0)
    P = physicalspace(H2, 1)
    hop = convert(TensorMap, H2)
    gs = FiniteMPS(rand, ComplexF64, L, P, Vect[FermionParity](0 => 8, 1 => 8))
    normalize!(gs)
    k = 2π / L
    qp, b0, ev = project_tangent(hop, gs, k)
    amps = [cis(k * j) / sqrt(L - 1) for j in 1:(L - 1)]
    ref = nothing
    for s in 1:(L - 1)
        qp_s, b0_s, = project_tangent(hop, s, gs)
        term = scale(qp_s, amps[s] * b0_s)
        ref = isnothing(ref) ? term : add(ref, term)
    end
    @test norm(scale(qp, b0) - ref) < 1.0e-10
end

@testset "multi-site fermionic operators with an odd bond" begin
    # c⁺c⁻, c⁺c⁺, … decompose into local MPOs whose bond carries odd fermion parity
    L = 4
    n_op = c_number(ComplexF64)
    P = space(n_op, 1)
    gs = FiniteMPS(rand, ComplexF64, L, P, Vect[fℤ₂](0 => 8, 1 => 8))
    normalize!(gs)
    ops = (
        "c⁺c⁻" => c_plusmin(ComplexF64), "c⁻c⁺" => c_minplus(ComplexF64),
        "c⁺c⁺" => c_plusplus(ComplexF64), "c⁻c⁻" => c_minmin(ComplexF64),
        "c⁺c⁻n" => c_plusmin(ComplexF64) ⊗ n_op, "nc⁺c⁺" => n_op ⊗ c_plusplus(ComplexF64),
        "c⁺c⁻1" => c_plusmin(ComplexF64) ⊗ id(P),
    )
    @testset "$name" for (name, op) in ops, s in 1:(L - numin(op) + 1)
        sites = Tuple(s:(s + numin(op) - 1))
        _, b0, ev = project_tangent(op, s, gs)
        ev_ref = expectation_value(gs, sites => op)
        @test ev ≈ ev_ref atol = 1.0e-10
        @test b0^2 ≈ real(expectation_value(gs, sites => op' * op)) - abs2(ev_ref) atol = 1.0e-10
    end
end
