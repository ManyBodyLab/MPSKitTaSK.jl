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
