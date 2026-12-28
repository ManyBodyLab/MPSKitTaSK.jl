using Test
using KrylovKit: KrylovKit
using VectorInterface: add, scale, zerovector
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
        @test integ_l32.tol ≈ MPSKit.Defaults.default_tol(Float32)
        @test integ_a32.tol ≈ MPSKit.Defaults.default_tol(Float32)

        explicit_l = KrylovKit.Lanczos(; tol = 1.0e-5)
        @test MPSKitTaSK._effective_integrator(explicit_l, qp32) == explicit_l

        # Custom basis is preserved across _retol and still recognized as default-tol in _effective_integrator
        custom_basis = KrylovKit.StridedBasisSpec()
        l_custom = KrylovKit.Lanczos(;
            tol = integ_l.tol, krylovdim = integ_l.krylovdim, maxiter = integ_l.maxiter,
            orth = integ_l.orth, eager = integ_l.eager, verbosity = integ_l.verbosity,
            basis = custom_basis,
        )
        a_custom = KrylovKit.Arnoldi(;
            tol = integ_a.tol, krylovdim = integ_a.krylovdim, maxiter = integ_a.maxiter,
            orth = integ_a.orth, eager = integ_a.eager, verbosity = integ_a.verbosity,
            basis = custom_basis,
        )
        l_custom32 = MPSKitTaSK._effective_integrator(l_custom, qp32)
        a_custom32 = MPSKitTaSK._effective_integrator(a_custom, qp32)
        @test l_custom32.basis === custom_basis
        @test a_custom32.basis === custom_basis
        @test l_custom32.tol ≈ MPSKit.Defaults.default_tol(Float32)
        @test a_custom32.tol ≈ MPSKit.Defaults.default_tol(Float32)
        @test MPSKitTaSK._retol(l_custom, 1.0e-4).basis === custom_basis
        @test MPSKitTaSK._retol(a_custom, 1.0e-4).basis === custom_basis
        @test MPSKitTaSK._reset_default_basis(l_custom).basis === KrylovKit.KrylovDefaults.basis
        @test MPSKitTaSK._reset_default_basis(a_custom).basis === KrylovKit.KrylovDefaults.basis

        # Storage-driven basis resolution is opt-in (off by default) and preserves explicit basis
        mktempdir() do tmpdir
            disk_st = MPSKit.DiskStorage(; dir = tmpdir, threshold = 0)
            mem_st = MPSKit.MemoryStorage()
            old_kbs = MPSKit.Defaults.krylov_basis_storage()
            try
                MPSKit.Defaults.set_krylov_basis_storage!(false)
                @test MPSKitTaSK._effective_integrator(integ_l, qp64; storage = disk_st, H = H64).basis isa
                    KrylovKit.OrthonormalBasisSpec
                @test MPSKitTaSK._effective_task_basis(KrylovKit.OrthonormalBasisSpec(), disk_st, qp64, H64) isa
                    KrylovKit.OrthonormalBasisSpec

                MPSKit.Defaults.set_krylov_basis_storage!(true)
                # MemoryStorage stays OrthonormalBasisSpec; DiskStorage attaches MmapBasisSpec
                @test MPSKitTaSK._effective_integrator(integ_l, qp64; storage = mem_st, H = H64).basis isa
                    KrylovKit.OrthonormalBasisSpec
                integ_disk = MPSKitTaSK._effective_integrator(integ_l, qp32; storage = disk_st, H = H32)
                @test integ_disk.basis isa MPSKit.MmapBasisSpec
                @test integ_disk.tol ≈ MPSKit.Defaults.default_tol(Float32)
                # Explicit custom basis is never overridden by storage
                @test MPSKitTaSK._effective_integrator(l_custom, qp32; storage = disk_st, H = H32).basis ===
                    custom_basis
                @test MPSKitTaSK._effective_task_basis(KrylovKit.OrthonormalBasisSpec(), disk_st, qp64, H64) isa
                    MPSKit.MmapBasisSpec
                @test MPSKitTaSK._effective_task_basis(custom_basis, disk_st, qp64, H64) === custom_basis
            finally
                MPSKit.Defaults.set_krylov_basis_storage!(old_kbs)
            end
        end
    end

    @testset "Pluggable Krylov basis specs through TaSK & TDVP solvers" begin
        H, gs, envs = finite_heisenberg(U1Irrep)
        S, _ = spin_probe(U1Irrep; spin = 1 // 2)
        k = 2π / length(gs)
        qp, b0, ev = project_tangent(S, gs, k)

        alg_def = TaSK(; krylovdim = 20, verbosity = 0)
        @test alg_def.basis === KrylovKit.OrthonormalBasisSpec()
        res_def = task_lanczos(H, qp, alg_def, envs, envs; b0, expval = ev, store_basis = true)

        # StridedBasisSpec through task_lanczos and task_spectrum (non-vacuous: must allocate StridedBasis on QP)
        strided_spec = KrylovKit.StridedBasisSpec()
        @test KrylovKit.flatstorage(qp) !== nothing
        @test KrylovKit.allocate_basis(strided_spec, qp, 20) isa KrylovKit.StridedBasis
        let E_ref = MPSKit.effective_excitation_renormalization_energy(H, qp, envs, envs),
                H_eff = MPSKit.EffectiveExcitationHamiltonian(H, envs, envs, E_ref),
                op = MPSKitTaSK._ExcitationOp(H_eff, alg_def.alg_environments, alg_def.backend)
            try
                iter_s = KrylovKit.LanczosIterator(op, copy(qp), alg_def.orth; basis = strided_spec, maxdim = 20)
                fact_s = KrylovKit.initialize(iter_s)
                @test fact_s.V isa KrylovKit.StridedBasis
            finally
                MPSKit.release!(H_eff)
            end
        end
        alg_strided = TaSK(; krylovdim = 20, verbosity = 0, basis = strided_spec)
        @test alg_strided.basis === strided_spec
        res_strided = task_lanczos(H, qp, alg_strided, envs, envs; b0, expval = ev, store_basis = true)
        @test res_strided.energies ≈ res_def.energies atol = 1.0e-12
        @test res_strided.weights ≈ res_def.weights atol = 1.0e-12
        @test diag(res_strided.T_kr) ≈ diag(res_def.T_kr) atol = 1.0e-12
        @test diag(res_strided.T_kr, 1) ≈ diag(res_def.T_kr, 1) atol = 1.0e-12
        @test length(res_strided.basis) == length(res_def.basis)

        spec_strided = task_spectrum(H, S, gs, k, alg_strided; envs = envs)
        @test spec_strided.energies ≈ res_def.energies atol = 1.0e-12
        @test spec_strided.weights ≈ res_def.weights atol = 1.0e-12

        # MmapBasisSpec through task_lanczos, TDVP timestep, tdvp_correlator, and opt-in storage
        mktempdir() do tmpdir
            mmap_dir = mkpath(joinpath(tmpdir, "mmap_basis"))
            mmap_spec = MPSKit.MmapBasisSpec(; dir = mmap_dir, threshold = 0)
            live_before = MPSKit.LIVE_MAPPINGS[]
            b_mmap = KrylovKit.allocate_basis(mmap_spec, qp, 20)
            @test b_mmap isa MPSKit.MmapBasis
            @test b_mmap.storage isa MPSKit.MmapStorage && b_mmap.storage.handle !== nothing
            @test b_mmap.storage.dir == mmap_dir
            @test MPSKit.LIVE_MAPPINGS[] > live_before

            let E_ref = MPSKit.effective_excitation_renormalization_energy(H, qp, envs, envs),
                    H_eff = MPSKit.EffectiveExcitationHamiltonian(H, envs, envs, E_ref),
                    op = MPSKitTaSK._ExcitationOp(H_eff, alg_def.alg_environments, alg_def.backend)
                try
                    iter_m = KrylovKit.LanczosIterator(op, copy(qp), alg_def.orth; basis = mmap_spec, maxdim = 20)
                    fact_m = KrylovKit.initialize(iter_m)
                    @test fact_m.V isa MPSKit.MmapBasis
                    @test fact_m.V.storage isa MPSKit.MmapStorage && fact_m.V.storage.handle !== nothing
                    @test fact_m.V.storage.dir == mmap_dir
                finally
                    MPSKit.release!(H_eff)
                end
            end

            alg_mmap = TaSK(; krylovdim = 20, verbosity = 0, basis = mmap_spec)
            res_mmap = task_lanczos(H, qp, alg_mmap, envs, envs; b0, expval = ev, store_basis = true)
            @test res_mmap.energies ≈ res_def.energies atol = 1.0e-12
            @test res_mmap.weights ≈ res_def.weights atol = 1.0e-12
            @test diag(res_mmap.T_kr) ≈ diag(res_def.T_kr) atol = 1.0e-12

            # TDVP timestep & tdvp_correlator with StridedBasisSpec and MmapBasisSpec
            dt = 0.05
            times = [0.0, 0.05, 0.1]
            tdvp_def = TDVP()
            qp_t_def, _ = MPSKit.timestep(qp, H, 0.0, dt, tdvp_def; gs_envs = envs)
            C_def = tdvp_correlator(H, qp, times; alg = tdvp_def, envs = envs)

            for bspec in (strided_spec, mmap_spec)
                tdvp_b = TDVP(; integrator = KrylovKit.Lanczos(; basis = bspec))
                qp_t_b, _ = MPSKit.timestep(qp, H, 0.0, dt, tdvp_b; gs_envs = envs)
                @test norm(qp_t_b - qp_t_def) < 1.0e-11
                C_b = tdvp_correlator(H, qp, times; alg = tdvp_b, envs = envs)
                @test C_b ≈ C_def atol = 1.0e-11
            end

            # Opt-in storage-driven basis on DiskStorage environments
            disk_dir = mkpath(joinpath(tmpdir, "disk_envs"))
            disk_st = MPSKit.DiskStorage(; dir = disk_dir, threshold = 0)
            envs_disk = MPSKit.environments(gs, H, gs; storage = disk_st)
            old_kbs = MPSKit.Defaults.krylov_basis_storage()
            try
                MPSKit.Defaults.set_krylov_basis_storage!(true)
                eff_spec = MPSKitTaSK._effective_task_basis(alg_def.basis, envs_disk.storage, qp, H)
                @test eff_spec isa MPSKit.MmapBasisSpec
                @test KrylovKit.allocate_basis(eff_spec, qp, 20) isa MPSKit.MmapBasis
                res_kbs = task_lanczos(H, qp, alg_def, envs_disk, envs_disk; b0, expval = ev)
                @test res_kbs.energies ≈ res_def.energies atol = 1.0e-12
                @test res_kbs.weights ≈ res_def.weights atol = 1.0e-12
                qp_t_kbs, _ = MPSKit.timestep(qp, H, 0.0, dt, tdvp_def; gs_envs = envs_disk)
                @test norm(qp_t_kbs - qp_t_def) < 1.0e-11
            finally
                MPSKit.Defaults.set_krylov_basis_storage!(old_kbs)
            end
        end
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

        # CPU arrays and SubArray views are recognized as host arrays and stay on host
        buf = copy(W_sz.data)
        @test MPSKitTaSK._is_host_array(buf)
        @test MPSKitTaSK._is_host_array(view(buf, :))
        @test MPSKitTaSK._is_host_array(view(view(buf, :), 1:2))
        @test MPSKitTaSK._ensure_gpu_eltype(W_sz, Float32) === W_sz
        W_conv = MPSKitTaSK._convert_storage(W_sz, ref_f32, Float32)
        @test W_conv.data isa Vector{Float32}
        @test scalartype(W_conv) === Float32
    end

    @testset "Real Float32 stays real for real ops and k ∈ {0, π}" begin
        qp_site, b0_site, ev_site = project_tangent(Sz_c64, 3, gs_f32)
        @test scalartype(qp_site) === Float32
        @test b0_site isa Float32
        @test ev_site isa Float32
        @test b0_site^2 ≈ 0.25f0 atol = 1.0f-3
        @test abs(ev_site) < 1.0f-3

        qp_k0, b0_k0, ev_k0 = project_tangent(Sz_c64, gs_f32, 0.0)
        @test scalartype(qp_k0) === Float32
        @test b0_k0 isa Float32
        @test ev_k0 isa Float32
        @test b0_k0 < 1.0f-3

        qp_kpi, b0_kpi, ev_kpi = project_tangent(Sz_c64, gs_f32, π)
        @test scalartype(qp_kpi) === Float32
        @test b0_kpi isa Float32
        @test ev_kpi isa Float32
        @test b0_kpi > 0.1f0

        qp_d, b0_d, ev_d = project_tangent(D_c64, 3, gs_f32)
        @test scalartype(qp_d) === Float32
        @test b0_d isa Float32
        @test ev_d isa Float32
        @test ev_d ≈ real(expectation_value(gs_f32, (3, 4) => D_c64)) atol = 1.0f-4

        qp_mpo, b0_mpo, ev_mpo = project_tangent(H_f32, gs_f32)
        @test scalartype(qp_mpo) === Float32
        @test b0_mpo isa Float32
        @test ev_mpo isa Float32
        @test b0_mpo < 1.0f-3
        @test ev_mpo ≈ real(expectation_value(gs_f32, H_f32)) atol = 1.0f-4

        # Zero-norm task_time_evolve always returns complex QP of matching precision
        qp_zero_f32 = MPSKit.LeftGaugedQP(zero, gs_f32, gs_f32; sector = one(Trivial))
        res_zero_f32 = task_lanczos(H_f32, qp_zero_f32, alg32; envs = envs_f32)
        @test isempty(res_zero_f32.energies)
        ϕt_zero_f32 = task_time_evolve(res_zero_f32, 0.5)
        @test scalartype(ϕt_zero_f32) === ComplexF32
        @test norm(ϕt_zero_f32) == 0.0f0
        ϕt_zero_f32_scaled = task_time_evolve(res_zero_f32, 0.5; scale_by_b0 = true)
        @test scalartype(ϕt_zero_f32_scaled) === ComplexF32
        @test norm(ϕt_zero_f32_scaled) == 0.0f0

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
        @test tangent_variance_2site(H_f32, qp_kpi) === 0.0f0
    end

    @testset "Real Float32 promotes to ComplexF32 for complex k, amplitudes, or ops" begin
        # Complex momentum k ∉ {0, π}
        qp_k, b0_k, ev_k = project_tangent(Sz_c64, gs_f32, k_complex)
        @test scalartype(qp_k) === ComplexF32
        @test b0_k isa Float32
        @test ev_k isa ComplexF32

        # Complex amplitudes and linearity check against single-site real projections
        amps = ComplexF64[0.5, 0.0, -0.5im, 0.0, 0.25, 0.0]
        qp_amps, b0_amps, ev_amps = project_tangent(Sz_c64, gs_f32; amplitudes = amps)
        @test scalartype(qp_amps) === ComplexF32
        @test b0_amps isa Float32
        @test ev_amps isa ComplexF32
        ref_amps = nothing
        for s in findall(!iszero, amps)
            qp_s, b0_s, = project_tangent(Sz_c64, s, gs_f32)
            term = scale(MPSKitTaSK._promote_qp_complex(qp_s), ComplexF32(amps[s]) * b0_s)
            ref_amps = isnothing(ref_amps) ? term : add(ref_amps, term)
        end
        @test norm(scale(qp_amps, b0_amps) - ref_amps) < 1.0f-4

        # Complex operator (σʸ) at real site / real momentum
        qp_sy, b0_sy, ev_sy = project_tangent(Sy_c64, 3, gs_f32)
        @test scalartype(qp_sy) === ComplexF32
        @test b0_sy isa Float32
        @test ev_sy isa ComplexF32
        @test b0_sy^2 ≈ 0.25f0 atol = 1.0f-3

        # Multi-site LocalMPO with cancelling complex bond phases matches real dimer projection
        Ws_d = local_mpo(D_c64)
        phase = cis(0.7)
        D_phased = LocalMPO([scale(Ws_d[1], phase), scale(Ws_d[2], conj(phase))])
        qp_d_ref, b0_d_ref, ev_d_ref = project_tangent(D_c64, 3, gs_f32)
        qp_d_ph, b0_d_ph, ev_d_ph = project_tangent(D_phased, 3, gs_f32)
        @test scalartype(qp_d_ph) === ComplexF32
        @test b0_d_ph ≈ b0_d_ref rtol = 1.0f-4
        @test ev_d_ph ≈ ComplexF32(ev_d_ref) atol = 1.0f-4
        @test norm(scale(qp_d_ph, b0_d_ph) - scale(MPSKitTaSK._promote_qp_complex(qp_d_ref), b0_d_ref)) < 1.0f-4

        # Complex-typed FiniteMPOHamiltonian and genuinely complex FiniteMPO on real Float32 gs
        H_c64 = heisenberg_XXX(ComplexF64, Trivial, FiniteChain(L); spin = 1 // 2)
        qp_Hc, b0_Hc, _ = project_tangent(H_c64, gs_f32)
        @test scalartype(qp_Hc) === ComplexF32
        @test b0_Hc isa Float32
        @test b0_Hc < 1.0f-3

        # Explicit complex envs supplied for real Float32 gs
        envs_Hc = MPSKit.environments(complex(gs_f32), H_c64, complex(gs_f32))
        qp_Hc_e, b0_Hc_e, ev_Hc_e = project_tangent(H_c64, gs_f32; envs = envs_Hc)
        @test scalartype(qp_Hc_e) === ComplexF32
        @test b0_Hc_e < 1.0f-3
        @test ev_Hc_e ≈ ComplexF32(expectation_value(gs_f32, H_f32)) atol = 1.0f-4

        envs_Hr_c = MPSKit.environments(complex(gs_f32), complex(H_f32), complex(gs_f32))
        qp_Hr_ce, b0_Hr_ce, ev_Hr_ce = project_tangent(H_f32, gs_f32; envs = envs_Hr_c)
        @test scalartype(qp_Hr_ce) === ComplexF32
        @test b0_Hr_ce < 1.0f-3
        @test ev_Hr_ce ≈ ComplexF32(expectation_value(gs_f32, H_f32)) atol = 1.0f-4

        MPO_sy = MPSKit.FiniteMPO(fill(first(local_mpo(Sy_c64)), L))
        qp_mpo_c, b0_mpo_c, _ = project_tangent(MPO_sy, gs_f32)
        @test scalartype(qp_mpo_c) === ComplexF32
        @test b0_mpo_c isa Float32

        # Direct project_tangent! on a real LeftGaugedQP with complex amplitudes
        qp_in = MPSKit.LeftGaugedQP(zero, gs_f32, gs_f32; sector = one(Trivial))
        qp_out, _ = project_tangent!(qp_in, fill(Sz_c64, L), gs_f32; amplitudes = amps)
        @test scalartype(qp_out) === ComplexF32

        # Direct project_tangent! on an already-complex LeftGaugedQP with real gs/ops/amplitudes mutates in-place
        gs_rand_f32 = FiniteMPS(rand, Float32, L, physicalspace(H_f32, 1), ℂ^4)
        normalize!(gs_rand_f32)
        qp_complex = zerovector(MPSKit.LeftGaugedQP(zero, gs_rand_f32, gs_rand_f32; sector = one(Trivial)), ComplexF32)
        qp_mut, ev_mut = project_tangent!(qp_complex, fill(Sz_c64, L), gs_rand_f32)
        @test qp_mut === qp_complex
        @test scalartype(qp_mut) === ComplexF32
        @test norm(qp_mut) > 1.0f-3
        @test ev_mut isa ComplexF32
        qp_ref_r, b0_ref_r, ev_ref_r = project_tangent(fill(Sz_c64, L), gs_rand_f32)
        @test norm(qp_mut) ≈ b0_ref_r rtol = 1.0f-4
        @test ev_mut ≈ ComplexF32(ev_ref_r) atol = 1.0f-4

        # Same with explicit real amplitudes on gs_f32
        amps_real = Float32[isodd(j) ? 1.0f0 : -1.0f0 for j in 1:L]
        qp_complex_stag = zerovector(MPSKit.LeftGaugedQP(zero, gs_f32, gs_f32; sector = one(Trivial)), ComplexF32)
        qp_mut_stag, ev_mut_stag = project_tangent!(qp_complex_stag, fill(Sz_c64, L), gs_f32; amplitudes = amps_real)
        @test qp_mut_stag === qp_complex_stag
        @test scalartype(qp_mut_stag) === ComplexF32
        @test norm(qp_mut_stag) > 1.0f-2
        @test ev_mut_stag isa ComplexF32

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

    @testset "Real Float32 SU2Irrep and FermionParity" begin
        # SU2Irrep real Float32 normalized singlet state with spin-1 LocalMPO and 2-site dimer
        H_su2_f32 = heisenberg_XXX(Float32, SU2Irrep, FiniteChain(L); spin = 1 // 2)
        gs_su2_f32 = FiniteMPS(rand, Float32, L, physicalspace(H_su2_f32, 1), finite_max_virtualspace(SU2Irrep))
        normalize!(gs_su2_f32)
        envs_su2_f32 = MPSKit.environments(gs_su2_f32, H_su2_f32, gs_su2_f32)
        S_su2_c64 = spin_vector_operator(ComplexF64, SU2Irrep; spin = 1 // 2)
        D_su2_c64 = spin_exchange_operator(ComplexF64, SU2Irrep; spin = 1 // 2)

        qp_su2_3, b0_su2_3, ev_su2_3 = project_tangent(S_su2_c64, 3, gs_su2_f32)
        @test scalartype(qp_su2_3) === Float32
        @test b0_su2_3^2 ≈ 0.75f0 atol = 1.0f-3
        @test ev_su2_3 === 0.0f0

        qp_su2_d, b0_su2_d, ev_su2_d = project_tangent(D_su2_c64, 3, gs_su2_f32)
        @test scalartype(qp_su2_d) === Float32
        @test ev_su2_d ≈ real(expectation_value(gs_su2_f32, (3, 4) => D_su2_c64)) atol = 1.0f-4

        qp_su2_k, b0_su2_k, _ = project_tangent(S_su2_c64, gs_su2_f32, k_complex)
        @test scalartype(qp_su2_k) === ComplexF32
        @test b0_su2_k > 0.1f0
        res_su2_k = task_spectrum(H_su2_f32, S_su2_c64, gs_su2_f32, k_complex, alg32; envs = envs_su2_f32)
        @test scalartype(res_su2_k.phi0) === ComplexF32
        @test scalartype(task_time_evolve(res_su2_k, 0.5)) === ComplexF32
        @test tangent_variance_2site(H_su2_f32, qp_su2_k) === 0.0f0

        # FermionParity real Float32 (2-site odd-bond c⁺c⁻ + 1-site odd-parity charged c⁺)
        L_f = 4
        n_op = c_number(ComplexF64)
        P_f = space(n_op, 1)
        @test sectortype(P_f) === FermionParity
        hop_c64 = c_plusmin(ComplexF64)
        gs_ferm_f32 = FiniteMPS(rand, Float32, L_f, P_f, Vect[FermionParity](0 => 8, 1 => 8))
        normalize!(gs_ferm_f32)
        qp_f2, b0_f2, ev_f2 = project_tangent(hop_c64, 2, gs_ferm_f32)
        @test scalartype(qp_f2) === Float32
        @test ev_f2 ≈ real(expectation_value(gs_ferm_f32, (2, 3) => hop_c64)) atol = 1.0f-4
        @test b0_f2^2 ≈ real(expectation_value(gs_ferm_f32, (2, 3) => hop_c64' * hop_c64)) - abs2(ev_f2) atol = 1.0f-4

        qp_fk, b0_fk, _ = project_tangent(hop_c64, gs_ferm_f32, 2π / L_f)
        @test scalartype(qp_fk) === ComplexF32
        @test b0_fk > 0.0f0

        Wp = insertleftunit(c_plus(ComplexF64), 1)
        qp_cp, b_cp, ev_cp = project_tangent(LocalMPO([Wp]), 2, gs_ferm_f32)
        @test scalartype(qp_cp) === Float32
        @test b_cp^2 ≈ 1.0f0 - real(expectation_value(gs_ferm_f32, 2 => n_op)) atol = 1.0f-4
        @test ev_cp === 0.0f0
    end

    @testset "truncated Float32 real & promoted tangent_variance_2site" begin
        L_v = 8
        H_v32 = heisenberg_XXX(Float32, SU2Irrep, FiniteChain(L_v); spin = 1 // 2)
        Vs_v = [isodd(b) ? SU2Space(1 // 2 => 2) : SU2Space(0 => 2, 1 => 1) for b in 1:(L_v - 1)]
        ψ0_v = FiniteMPS(rand, Float32, fill(SU2Space(1 // 2 => 1), L_v), Vs_v)
        alg_v = DMRG(;
            maxiter = 30, tol = 1.0e-5, verbosity = 0,
            alg_eigsolve = MPSKit.Defaults.alg_eigsolve(; tol = 1.0e-5, dynamic_tols = false),
        )
        gs_v32, envs_v32, = find_groundstate(ψ0_v, H_v32, alg_v)
        S_v32 = spin_vector_operator(Float32, SU2Irrep)
        H_vc32 = complex(H_v32)
        gs_vc32 = complex(gs_v32)
        envs_vc32 = MPSKit.environments(gs_vc32, H_vc32, gs_vc32)

        for k_v in (Float64(π), 2π / L_v)
            qp_v, = project_tangent(S_v32, gs_v32, k_v)
            @test k_v == Float64(π) ? (scalartype(qp_v) === Float32) : (scalartype(qp_v) === ComplexF32)
            v_real_gs = tangent_variance_2site(H_v32, qp_v; envs = envs_v32)
            @test v_real_gs isa Float32
            @test v_real_gs > 1.0f-6
            @test v_real_gs < Float32((L_v * 1.0)^2)
            qp_vc, = project_tangent(S_v32, gs_vc32, k_v)
            v_complex_gs = tangent_variance_2site(H_vc32, qp_vc; envs = envs_vc32)
            @test isapprox(v_real_gs, v_complex_gs; rtol = 1.0e-3)
        end
    end

    @testset "Real Float64 FiniteMPS promotes to ComplexF64 cleanly" begin
        H_f64 = heisenberg_XXX(Float64, Trivial, FiniteChain(L); spin = 1 // 2)
        gs_f64 = FiniteMPS(rand, Float64, L, physicalspace(H_f64, 1), ℂ^8)
        normalize!(gs_f64)
        envs_f64 = MPSKit.environments(gs_f64, H_f64, gs_f64)
        qp_r64, b0_r64, ev_r64 = project_tangent(Sz_c64, gs_f64, π)
        @test scalartype(qp_r64) === Float64
        @test b0_r64 > 0.0
        qp_s64, b0_s64, ev_s64 = project_tangent(Sz_c64, 3, gs_f64)
        @test scalartype(qp_s64) === Float64
        @test ev_s64 ≈ real(expectation_value(gs_f64, 3 => Sz_c64)) atol = 1.0e-12
        @test b0_s64^2 ≈ real(expectation_value(gs_f64, 3 => Sz_c64' * Sz_c64)) - abs2(ev_s64) atol = 1.0e-12

        qp_c64, b0_c64, _ = project_tangent(Sz_c64, gs_f64, k_complex)
        @test scalartype(qp_c64) === ComplexF64
        ref_k64 = nothing
        for s in 1:L
            qp_s, b0_s, = project_tangent(Sz_c64, s, gs_f64)
            term = scale(MPSKitTaSK._promote_qp_complex(qp_s), (cis(k_complex * s) / sqrt(L)) * b0_s)
            ref_k64 = isnothing(ref_k64) ? term : add(ref_k64, term)
        end
        @test norm(scale(qp_c64, b0_c64) - ref_k64) < 1.0e-10

        qp_sy64, _, _ = project_tangent(Sy_c64, 3, gs_f64)
        @test scalartype(qp_sy64) === ComplexF64

        qp_zero_f64 = MPSKit.LeftGaugedQP(zero, gs_f64, gs_f64; sector = one(Trivial))
        res_zero_f64 = task_lanczos(H_f64, qp_zero_f64, TaSK(; krylovdim = 20, verbosity = 0); envs = envs_f64)
        @test isempty(res_zero_f64.energies)
        @test scalartype(task_time_evolve(res_zero_f64, 0.5)) === ComplexF64

        res_r64 = task_spectrum(H_f64, Sz_c64, gs_f64, π, TaSK(; krylovdim = 20, verbosity = 0); envs = envs_f64)
        @test scalartype(task_time_evolve(res_r64, 0.5)) === ComplexF64
        qp_tdvp64, _ = MPSKit.timestep(qp_r64, H_f64, 0.0, 0.05, TDVP(); gs_envs = envs_f64)
        @test scalartype(qp_tdvp64) === ComplexF64
    end
end
