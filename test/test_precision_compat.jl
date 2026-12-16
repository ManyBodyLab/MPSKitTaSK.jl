using Test
using KrylovKit: KrylovKit
include("setup_models.jl")

function finite_heisenberg_f32(symmetry; L = 6)
    H = heisenberg_XXX(ComplexF32, symmetry, FiniteChain(L); spin = 1 // 2)
    ψ0 = FiniteMPS(rand, ComplexF32, L, physicalspace(H, 1), finite_max_virtualspace(symmetry))
    alg = DMRG2(;
        trunc = truncrank(64), maxiter = 20, tol = 1.0e-5, verbosity = 0,
        alg_eigsolve = MPSKit.Defaults.alg_eigsolve(; tol = 1.0e-5, dynamic_tols = false),
    )
    gs, envs, = find_groundstate(ψ0, H, alg)
    return H, gs, envs
end

spin_probe_f32(::Type{SU2Irrep}; spin) = spin_vector_operator(ComplexF32, SU2Irrep; spin), 3
spin_probe_f32(symmetry; spin) = S_z(ComplexF32, symmetry; spin), 1

dimer_probe_f32(::Type{SU2Irrep}; spin) = spin_exchange_operator(ComplexF32, SU2Irrep; spin)
dimer_probe_f32(symmetry; spin) = S_exchange(ComplexF32, symmetry; spin)

@testset "Precision & GPU compatibility helpers" begin
    H64, gs64, envs64 = finite_heisenberg(SU2Irrep)
    H32, gs32, envs32 = finite_heisenberg_f32(SU2Irrep)
    S64, = spin_probe(SU2Irrep; spin = 1 // 2)
    S32, = spin_probe_f32(SU2Irrep; spin = 1 // 2)

    qp64, _, _ = project_tangent(S64, 3, gs64)
    qp32, _, _ = project_tangent(S32, 3, gs32)

    @testset "_ref_tensor and _effective_backend" begin
        t = gs32.AC[3]
        @test MPSKitTaSK._ref_tensor(t) === t
        @test MPSKitTaSK._ref_tensor(qp32) === first(qp32.Xs)
        @test MPSKitTaSK._ref_tensor(gs32) isa AbstractTensorMap
        @test isnothing(MPSKitTaSK._ref_tensor([1.0, 2.0]))

        b = MPSKit.Defaults.backend()
        @test MPSKitTaSK._effective_backend(b, qp32) === b
        @test MPSKitTaSK._effective_backend(b, gs32) === b
    end

    @testset "_ExcitationOp" begin
        E = MPSKit.effective_excitation_renormalization_energy(H32, qp32, envs32, envs32)
        H_eff = MPSKit.EffectiveExcitationHamiltonian(H32, envs32, envs32, E)
        alg_env = MPSKit.Defaults.alg_environments(; dynamic_tols = false)
        b = MPSKitTaSK._effective_backend(MPSKit.Defaults.backend(), qp32)
        op = MPSKitTaSK._ExcitationOp(H_eff, alg_env, b)
        @test isconcretetype(typeof(op))
        y_op = op(qp32)
        y_ref = H_eff(qp32, alg_env; backend = b)
        @test norm(y_op - y_ref) < 1.0f-6
    end

    @testset "_tensor_norm2_f64, _qp_norm, _match_storage, _match_dt" begin
        t32 = first(qp32.Xs)
        @test MPSKitTaSK._tensor_norm2_f64(t32) isa Float64
        @test MPSKitTaSK._tensor_norm2_f64(t32) ≈ Float64(norm(t32))^2 rtol = 1.0e-5
        @test MPSKitTaSK._qp_norm(qp32) isa Float64
        @test MPSKitTaSK._qp_norm(qp32) ≈ norm(qp32) rtol = 1.0e-5

        W32 = first(local_mpo(S32))
        @test MPSKitTaSK._match_storage(W32, gs32.AC[3]) === W32

        @test MPSKitTaSK._match_dt(0.05, qp32) === 0.05f0
        dt_c32 = MPSKitTaSK._match_dt(-0.05im, qp32)
        @test dt_c32 isa ComplexF32 && dt_c32 == ComplexF32(0.0f0, -0.05f0)
        @test MPSKitTaSK._match_dt(0.05, qp64) === 0.05
    end

    @testset "_effective_integrator" begin
        integ_l = MPSKit.Defaults.alg_expsolve()
        integ_a = MPSKit.Defaults.alg_expsolve(; ishermitian = false)
        @test MPSKitTaSK._effective_integrator(integ_l, qp64) == integ_l
        @test MPSKitTaSK._effective_integrator(integ_a, qp64) == integ_a

        integ_l32 = MPSKitTaSK._effective_integrator(integ_l, qp32)
        integ_a32 = MPSKitTaSK._effective_integrator(integ_a, qp32)
        @test integ_l32 isa KrylovKit.Lanczos
        @test integ_a32 isa KrylovKit.Arnoldi
        @test integ_l32.tol > integ_l.tol
        @test integ_a32.tol > integ_a.tol
        @test integ_l32.tol ≈ Float64(eps(Float32)^(3 / 4))
        @test integ_a32.tol ≈ Float64(eps(Float32)^(3 / 4))

        explicit_l = KrylovKit.Lanczos(; tol = 1.0e-5)
        @test MPSKitTaSK._effective_integrator(explicit_l, qp32) == explicit_l
    end
end

@testset "Float32 / ComplexF32 end-to-end TaSK" begin
    alg32 = TaSK(; krylovdim = 20, tol = 1.0e-5, verbosity = 0)
    alg64 = TaSK(; krylovdim = 20, verbosity = 0)
    k = 2π / 6

    # Exact ComplexF64 SU(2) reference moments (symmetry-independent on exact L=6 ground state)
    H64, gs64, envs64 = finite_heisenberg(SU2Irrep)
    S64, mult64 = spin_probe(SU2Irrep; spin = 1 // 2)
    ref_moments64 = pole_moments(task_spectrum(H64, S64, gs64, k, alg64; envs = envs64), 2) ./ mult64

    @testset "$symmetry" for symmetry in SYMMETRIES
        H32, gs32, envs32 = finite_heisenberg_f32(symmetry)
        S32, mult32 = spin_probe_f32(symmetry; spin = 1 // 2)
        D32 = dimer_probe_f32(symmetry; spin = 1 // 2)

        # Projection preserves ComplexF32/Float32 (1-site, 2-site, and MPO Hamiltonian)
        qp32, b0_32, ev32 = project_tangent(S32, gs32, k)
        @test scalartype(qp32) === ComplexF32
        @test b0_32 isa Float32
        @test ev32 isa ComplexF32

        qpD32, b0D_32, evD32 = project_tangent(D32, 3, gs32)
        @test scalartype(qpD32) === ComplexF32
        @test b0D_32 isa Float32
        @test evD32 isa ComplexF32

        qpH32, b0H_32, _ = project_tangent(H32, gs32)
        @test scalartype(qpH32) === ComplexF32
        @test b0H_32 isa Float32
        @test b0H_32 < 1.0f-3

        # TaSK Lanczos matches Float64 reference
        res32 = task_spectrum(H32, S32, gs32, k, alg32; envs = envs32)
        @test eltype(res32.energies) === Float32
        @test eltype(res32.weights) === Float32
        @test res32.b0 isa Float32
        @test sum(res32.weights) ≈ res32.b0^2 rtol = 1.0e-4
        @test pole_moments(res32, 2) ./ mult32 ≈ ref_moments64 rtol = 1.0e-3

        # Time evolution preserves ComplexF32 even when passed Float64 t / dt
        ϕt32 = task_time_evolve(res32, 0.5)
        @test scalartype(ϕt32) === ComplexF32
        @test norm(ϕt32) ≈ 1.0f0 atol = 1.0f-4
        @test dot(res32.phi0, ϕt32) * res32.b0^2 ≈ evaluate_correlator(res32, 0.5f0) rtol = 1.0e-4

        qp_step, _ = MPSKit.timestep(qp32, H32, 0.0, 0.05, TDVP(); gs_envs = envs32)
        @test scalartype(qp_step) === ComplexF32
        qp_task, _ = MPSKit.timestep(qp32, H32, 0.0, 0.05, alg32; gs_envs = envs32)
        @test scalartype(qp_task) === ComplexF32
        @test abs(dot(qp_step, qp_task)) / (norm(qp_step) * norm(qp_task)) ≈ 1.0f0 atol = 1.0f-4

        ts = [0.0, 0.25, 0.5]
        C_tdvp = b0_32^2 .* tdvp_correlator(H32, qp32, ts; envs = envs32)
        @test eltype(C_tdvp) === ComplexF32
        @test C_tdvp ≈ evaluate_correlator(res32, Float32.(ts)) atol = 1.0e-3

        # Default TaSK() on ComplexF32 exercises tol_eff floor
        res32_def = task_spectrum(H32, S32, gs32, k, TaSK(; krylovdim = 20, verbosity = 0); envs = envs32)
        @test sum(res32_def.weights) ≈ res32_def.b0^2 rtol = 1.0e-4

        # 2-site tangent variance returns Float32
        v32 = tangent_variance_2site(H32, qp32; envs = envs32)
        @test v32 isa Float32
        @test v32 == 0.0f0
    end

    @testset "truncated ComplexF32 tangent_variance_2site" begin
        L = 8
        H32 = heisenberg_XXX(ComplexF32, SU2Irrep, FiniteChain(L); spin = 1 // 2)
        Vs = [isodd(b) ? SU2Space(1 // 2 => 2) : SU2Space(0 => 2, 1 => 1) for b in 1:(L - 1)]
        ψ0 = FiniteMPS(rand, ComplexF32, fill(SU2Space(1 // 2 => 1), L), Vs)
        alg = DMRG(;
            maxiter = 30, tol = 1.0e-5, verbosity = 0,
            alg_eigsolve = MPSKit.Defaults.alg_eigsolve(; tol = 1.0e-5, dynamic_tols = false),
        )
        gs32, envs32, = find_groundstate(ψ0, H32, alg)
        S32 = spin_vector_operator(ComplexF32, SU2Irrep)
        qp32, = project_tangent(S32, gs32, 2π / L)
        v32 = tangent_variance_2site(H32, qp32; envs = envs32)
        @test v32 isa Float32
        @test v32 > 1.0f-6
        @test v32 < Float32((L * 1.0)^2)
    end
end

@testset "Real Float32 / Float64 FiniteMPS precision & complex-op promotion" begin
    L = 6
    k_complex = 2π / L
    alg32 = TaSK(; krylovdim = 20, tol = 1.0e-5, verbosity = 0)
    H_f32 = heisenberg_XXX(Float32, Trivial, FiniteChain(L); spin = 1 // 2)
    ψ0_f32 = FiniteMPS(rand, Float32, L, physicalspace(H_f32, 1), finite_max_virtualspace(Trivial))
    gs_f32, envs_f32, = find_groundstate(
        ψ0_f32, H_f32,
        DMRG2(;
            trunc = truncrank(64), maxiter = 20, tol = 1.0e-5, verbosity = 0,
            alg_eigsolve = MPSKit.Defaults.alg_eigsolve(; tol = 1.0e-5, dynamic_tols = false),
        ),
    )

    Sz_c64 = S_z(ComplexF64, Trivial; spin = 1 // 2)
    Sy_c64 = S_y(ComplexF64, Trivial; spin = 1 // 2)
    D_c64 = S_exchange(ComplexF64, Trivial; spin = 1 // 2)

    @testset "_match_storage precision adaptation" begin
        ref_f32 = gs_f32.AC[3]
        W_sz = first(local_mpo(Sz_c64))
        W_sy = first(local_mpo(Sy_c64))

        W_sz_matched = MPSKitTaSK._match_storage(W_sz, ref_f32)
        @test scalartype(W_sz_matched) === Float32
        W_sy_matched = MPSKitTaSK._match_storage(W_sy, ref_f32)
        @test scalartype(W_sy_matched) === ComplexF32

        Ws_sz_matched = MPSKitTaSK._match_storage_vec(local_mpo(Sz_c64), ref_f32)
        @test eltype(Ws_sz_matched) <: TensorMap{Float32}
        Ws_sy_matched = MPSKitTaSK._match_storage_vec(local_mpo(Sy_c64), ref_f32)
        @test eltype(Ws_sy_matched) <: TensorMap{ComplexF32}
    end

    @testset "Real Float32 stays real for real ops and k ∈ {0, π}" begin
        qp_site, b0_site, ev_site = project_tangent(Sz_c64, 3, gs_f32)
        @test scalartype(qp_site) === Float32
        @test b0_site isa Float32
        @test ev_site isa Float32

        qp_k0, b0_k0, ev_k0 = project_tangent(Sz_c64, gs_f32, 0.0)
        @test scalartype(qp_k0) === Float32
        @test b0_k0 isa Float32
        @test ev_k0 isa Float32

        qp_kpi, b0_kpi, ev_kpi = project_tangent(Sz_c64, gs_f32, π)
        @test scalartype(qp_kpi) === Float32
        @test b0_kpi isa Float32
        @test ev_kpi isa Float32

        qp_d, b0_d, ev_d = project_tangent(D_c64, 3, gs_f32)
        @test scalartype(qp_d) === Float32
        @test b0_d isa Float32
        @test ev_d isa Float32

        qp_mpo, b0_mpo, ev_mpo = project_tangent(H_f32, gs_f32)
        @test scalartype(qp_mpo) === Float32
        @test b0_mpo isa Float32
        @test ev_mpo isa Float32
        @test b0_mpo < 1.0f-3

        # Real time evolution from real Float32 QP promotes cleanly to ComplexF32 without InexactError
        res_real = task_spectrum(H_f32, Sz_c64, gs_f32, π, alg32; envs = envs_f32)
        @test scalartype(res_real.phi0) === Float32
        @test eltype(res_real.energies) === Float32
        ϕt = task_time_evolve(res_real, 0.5)
        @test scalartype(ϕt) === ComplexF32
        @test norm(ϕt) ≈ 1.0f0 atol = 1.0f-4
        @test dot(MPSKitTaSK._promote_qp_complex(res_real.phi0), ϕt) * res_real.b0^2 ≈
            evaluate_correlator(res_real, 0.5f0) rtol = 1.0e-4

        qp_tdvp, _ = MPSKit.timestep(qp_kpi, H_f32, 0.0, 0.05, TDVP(); gs_envs = envs_f32)
        @test scalartype(qp_tdvp) === ComplexF32
        qp_task, _ = MPSKit.timestep(qp_kpi, H_f32, 0.0, 0.05, alg32; gs_envs = envs_f32)
        @test scalartype(qp_task) === ComplexF32
        @test abs(dot(qp_tdvp, qp_task)) / (norm(qp_tdvp) * norm(qp_task)) ≈ 1.0f0 atol = 1.0f-4

        ts = [0.0, 0.25, 0.5]
        C_tdvp = b0_kpi^2 .* tdvp_correlator(H_f32, qp_kpi, ts; envs = envs_f32)
        @test eltype(C_tdvp) === ComplexF32
        @test C_tdvp ≈ evaluate_correlator(res_real, Float32.(ts)) atol = 1.0e-3

        @test tangent_variance_2site(H_f32, qp_kpi; envs = envs_f32) === 0.0f0
    end

    @testset "Real Float32 promotes to ComplexF32 for complex k, amplitudes, or ops" begin
        # Complex momentum k ∉ {0, π}
        qp_k, b0_k, ev_k = project_tangent(Sz_c64, gs_f32, k_complex)
        @test scalartype(qp_k) === ComplexF32
        @test b0_k isa Float32
        @test ev_k isa ComplexF32

        # Complex amplitudes
        amps = ComplexF64[0.5, 0.0, -0.5im, 0.0, 0.25, 0.0]
        qp_amps, b0_amps, ev_amps = project_tangent(Sz_c64, gs_f32; amplitudes = amps)
        @test scalartype(qp_amps) === ComplexF32
        @test b0_amps isa Float32
        @test ev_amps isa ComplexF32

        # Complex operator (σʸ) at real site / real momentum
        qp_sy, b0_sy, ev_sy = project_tangent(Sy_c64, 3, gs_f32)
        @test scalartype(qp_sy) === ComplexF32
        @test b0_sy isa Float32
        @test ev_sy isa ComplexF32

        # Complex-typed FiniteMPOHamiltonian and genuinely complex FiniteMPO on real Float32 gs
        H_c64 = heisenberg_XXX(ComplexF64, Trivial, FiniteChain(L); spin = 1 // 2)
        qp_Hc, b0_Hc, _ = project_tangent(H_c64, gs_f32)
        @test scalartype(qp_Hc) === ComplexF32
        @test b0_Hc isa Float32
        @test b0_Hc < 1.0f-3

        MPO_sy = MPSKit.FiniteMPO(fill(first(local_mpo(Sy_c64)), L))
        qp_mpo_c, b0_mpo_c, _ = project_tangent(MPO_sy, gs_f32)
        @test scalartype(qp_mpo_c) === ComplexF32
        @test b0_mpo_c isa Float32

        # Direct project_tangent! on a real LeftGaugedQP with complex amplitudes
        qp_in = MPSKit.LeftGaugedQP(zero, gs_f32, gs_f32; sector = one(Trivial))
        qp_out, _ = project_tangent!(qp_in, fill(Sz_c64, L), gs_f32; amplitudes = amps)
        @test scalartype(qp_out) === ComplexF32

        # End-to-end TaSK + TDVP + time_evolve on real Float32 gs with complex momentum
        res_k = task_spectrum(H_f32, Sz_c64, gs_f32, k_complex, alg32; envs = envs_f32)
        @test scalartype(res_k.phi0) === ComplexF32
        @test eltype(res_k.energies) === Float32
        ϕt_k = task_time_evolve(res_k, 0.5)
        @test scalartype(ϕt_k) === ComplexF32
        @test norm(ϕt_k) ≈ 1.0f0 atol = 1.0f-4

        ts = [0.0, 0.25, 0.5]
        C_tdvp_k = b0_k^2 .* tdvp_correlator(H_f32, qp_k, ts; envs = envs_f32)
        @test eltype(C_tdvp_k) === ComplexF32
        @test C_tdvp_k ≈ evaluate_correlator(res_k, Float32.(ts)) atol = 1.0e-3
    end

    @testset "Real Float64 FiniteMPS promotes to ComplexF64 cleanly" begin
        H_f64 = heisenberg_XXX(Float64, Trivial, FiniteChain(L); spin = 1 // 2)
        gs_f64 = FiniteMPS(rand, Float64, L, physicalspace(H_f64, 1), ℂ^8)
        normalize!(gs_f64)
        envs_f64 = MPSKit.environments(gs_f64, H_f64, gs_f64)
        qp_r64, b0_r64, _ = project_tangent(Sz_c64, gs_f64, π)
        @test scalartype(qp_r64) === Float64
        qp_c64, b0_c64, _ = project_tangent(Sz_c64, gs_f64, k_complex)
        @test scalartype(qp_c64) === ComplexF64
        qp_sy64, _, _ = project_tangent(Sy_c64, 3, gs_f64)
        @test scalartype(qp_sy64) === ComplexF64

        res_r64 = task_spectrum(H_f64, Sz_c64, gs_f64, π, TaSK(; krylovdim = 20, verbosity = 0); envs = envs_f64)
        @test scalartype(task_time_evolve(res_r64, 0.5)) === ComplexF64
        qp_tdvp64, _ = MPSKit.timestep(qp_r64, H_f64, 0.0, 0.05, TDVP(); gs_envs = envs_f64)
        @test scalartype(qp_tdvp64) === ComplexF64
    end
end
