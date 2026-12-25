# Standalone GPU verification hook for `offload_basis = true` on CUDA hardware.
# Not picked up by CPU `test/runtests.jl` (filename does not start with `test_`).
#
# Usage on a GPU host (e.g. `afeuerpfeil-gpu-1`):
#   JULIA_NO_SYSIMAGE=1 ~/bin/julia --startup-file=no --project=<gpu_env> test/cuda_offload_basis.jl

using Test
using LinearAlgebra
using Random: MersenneTwister
using Adapt: adapt
using CUDA: CUDA, CuArray
using KrylovKit: KrylovKit
using TensorKit
using MPSKit
using MPSKitModels
using MPSKitTaSK

@assert CUDA.functional() "CUDA device required for test/cuda_offload_basis.jl"
CUDA.allowscalar(false)

@testset "CUDA offload_basis parity & VRAM reduction" begin
    rng = MersenneTwister(42)
    L = 8
    k = 2π / L
    H_cpu = heisenberg_XXX(ComplexF32, U1Irrep, FiniteChain(L); spin = 1 // 2)
    ψ0_cpu = FiniteMPS((T, V) -> rand(rng, T, V), ComplexF32, L, physicalspace(H_cpu, 1), U1Space(0 => 4, 1 // 2 => 4, -1 // 2 => 4, 1 => 2, -1 => 2))
    gs_cpu, _, _ = find_groundstate(ψ0_cpu, H_cpu, DMRG(; maxiter = 10, tol = 1.0e-5, verbosity = 0))
    S_cpu = S_z(ComplexF32, U1Irrep; spin = 1 // 2)

    H_gpu = adapt(CuArray, H_cpu)
    gs_gpu = adapt(CuArray, gs_cpu)
    envs_gpu = MPSKit.environments(gs_gpu, H_gpu, gs_gpu)
    qp_gpu, b0, ev = project_tangent(S_cpu, gs_gpu, k)

    @test !MPSKitTaSK._is_host_qp(qp_gpu)

    alg = TaSK(; krylovdim = 30, tol = 1.0e-5, verbosity = 0)
    res_gpu = task_lanczos(H_gpu, qp_gpu, alg, envs_gpu, envs_gpu; b0, expval = ev, store_basis = false, offload_basis = false)
    res_off_nostore = task_lanczos(H_gpu, qp_gpu, alg, envs_gpu, envs_gpu; b0, expval = ev, store_basis = false, offload_basis = true)
    res_off_store = task_lanczos(H_gpu, qp_gpu, alg, envs_gpu, envs_gpu; b0, expval = ev, store_basis = true, offload_basis = true)

    @test res_off_nostore.energies ≈ res_gpu.energies atol = 1.0f-4
    @test res_off_nostore.weights ≈ res_gpu.weights atol = 1.0f-4
    @test diag(res_off_nostore.T_kr) ≈ diag(res_gpu.T_kr) atol = 1.0f-4
    @test diag(res_off_nostore.T_kr, 1) ≈ diag(res_gpu.T_kr, 1) atol = 1.0f-4
    @test isempty(res_off_nostore.basis)
    @test !MPSKitTaSK._is_host_qp(res_off_nostore.phi0)

    @test res_off_store.energies ≈ res_gpu.energies atol = 1.0f-4
    @test res_off_store.weights ≈ res_gpu.weights atol = 1.0f-4
    @test length(res_off_store.basis) == length(res_off_store.energies)
    @test MPSKitTaSK._is_host_qp(res_off_store.phi0)
    @test all(MPSKitTaSK._is_host_qp, res_off_store.basis)
    @test MPSKitTaSK._is_host_array(first(res_off_store.phi0.VLs).data)
    @test MPSKitTaSK._is_host_array(MPSKitTaSK._ref_tensor(res_off_store.phi0.left_gs).data)
    @test all(b -> b.left_gs === res_off_store.phi0.left_gs && b.VLs === res_off_store.phi0.VLs, res_off_store.basis)
    @test MPSKitTaSK._is_host_array(res_off_store.phi0[1].data)
    @test MPSKitTaSK._is_host_array(res_off_store.basis[1][1].data)
    ϕt_off = task_time_evolve(res_off_store, 0.5)
    @test MPSKitTaSK._is_host_qp(ϕt_off)
    @test MPSKitTaSK._is_host_array(ϕt_off[1].data)

    # Full task_spectrum forwarding on GPU
    spec_gpu = task_spectrum(H_gpu, S_cpu, gs_gpu, k, alg; envs = envs_gpu, store_basis = false, offload_basis = false)
    spec_off = task_spectrum(H_gpu, S_cpu, gs_gpu, k, alg; envs = envs_gpu, store_basis = false, offload_basis = true)
    @test spec_off.energies ≈ spec_gpu.energies atol = 1.0f-4
    @test spec_off.weights ≈ spec_gpu.weights atol = 1.0f-4

    # Parity across all 6 KrylovKit orthogonalizers on real CUDA GPU
    @testset "GPU orthogonalizer parity ($(typeof(orth)))" for orth in (
            KrylovKit.ModifiedGramSchmidt2(),
            KrylovKit.ClassicalGramSchmidt2(),
            KrylovKit.ModifiedGramSchmidtIR(),
            KrylovKit.ClassicalGramSchmidtIR(),
            KrylovKit.ModifiedGramSchmidt(),
            KrylovKit.ClassicalGramSchmidt(),
        )
        alg_o = TaSK(; krylovdim = 20, tol = 1.0e-5, verbosity = 0, orth = orth)
        ref_o = task_lanczos(H_gpu, qp_gpu, alg_o, envs_gpu, envs_gpu; b0, expval = ev, store_basis = false, offload_basis = false)
        off_ns = task_lanczos(H_gpu, qp_gpu, alg_o, envs_gpu, envs_gpu; b0, expval = ev, store_basis = false, offload_basis = true)
        off_st = task_lanczos(H_gpu, qp_gpu, alg_o, envs_gpu, envs_gpu; b0, expval = ev, store_basis = true, offload_basis = true)
        @test off_ns.energies ≈ ref_o.energies atol = 1.0f-4
        @test off_ns.weights ≈ ref_o.weights atol = 1.0f-4
        @test diag(off_ns.T_kr) ≈ diag(ref_o.T_kr) atol = 1.0f-4
        @test diag(off_ns.T_kr, 1) ≈ diag(ref_o.T_kr, 1) atol = 1.0f-4
        @test off_st.energies ≈ ref_o.energies atol = 1.0f-4
        @test off_st.weights ≈ ref_o.weights atol = 1.0f-4
        @test MPSKitTaSK._is_host_qp(off_st.phi0)
        @test all(MPSKitTaSK._is_host_qp, off_st.basis)
    end

    # reuse_phi0 = false preserves caller's GPU phi0; reuse_phi0 = true matches numerically
    qp_snap = copy(qp_gpu)
    res_keep = task_lanczos(H_gpu, qp_gpu, alg, envs_gpu, envs_gpu; b0, expval = ev, store_basis = false, offload_basis = true, reuse_phi0 = false)
    @test norm(qp_gpu - qp_snap) == 0.0f0
    qp_mut = copy(qp_gpu)
    res_reuse = task_lanczos(H_gpu, qp_mut, alg, envs_gpu, envs_gpu; b0, expval = ev, store_basis = false, offload_basis = true, reuse_phi0 = true)
    @test res_reuse.energies ≈ res_keep.energies atol = 1.0f-5
    @test res_reuse.weights ≈ res_keep.weights atol = 1.0f-5

    @testset "GPU disk_basis + mid-Krylov checkpoint interrupt/resume bit-exact parity & VRAM stability" begin
        function _assert_bit_exact(a::TaSKResult, b::TaSKResult)
            @test a.energies == b.energies
            @test a.weights == b.weights
            @test diag(a.T_kr) == diag(b.T_kr)
            if length(a.energies) > 1
                @test diag(a.T_kr, 1) == diag(b.T_kr, 1)
            end
            @test a.b0 == b.b0
            @test a.expval == b.expval
            return nothing
        end

        alg_15 = TaSK(; krylovdim = 15, tol = 1.0e-5, verbosity = 0)
        alg_5 = TaSK(; krylovdim = 5, tol = 1.0e-5, verbosity = 0)

        res_ram_15 = task_lanczos(H_gpu, qp_gpu, alg_15, envs_gpu, envs_gpu; b0, expval = ev, store_basis = false, offload_basis = true)
        res_disk_15 = task_lanczos(
            H_gpu, qp_gpu, alg_15, envs_gpu, envs_gpu;
            b0, expval = ev, store_basis = false, offload_basis = true, disk_basis = true,
        )
        _assert_bit_exact(res_disk_15, res_ram_15)

        res_disk_store = task_lanczos(
            H_gpu, qp_gpu, alg_15, envs_gpu, envs_gpu;
            b0, expval = ev, store_basis = true, offload_basis = true, disk_basis = true,
        )
        _assert_bit_exact(res_disk_store, res_ram_15)
        @test length(res_disk_store.basis) == length(res_ram_15.energies)
        @test MPSKitTaSK._is_host_qp(res_disk_store.phi0)
        @test all(MPSKitTaSK._is_host_qp, res_disk_store.basis)

        # Interrupt at k=5, resume to k=15 on CUDA GPU -> BIT-FOR-BIT IDENTICAL!
        mktempdir() do ckpt_dir
            ev1 = Any[]
            task_lanczos(
                H_gpu, qp_gpu, alg_5, envs_gpu, envs_gpu;
                b0, expval = ev, store_basis = false, offload_basis = true,
                checkpoint_dir = ckpt_dir, checkpoint_every = 3,
                on_checkpoint = e -> push!(ev1, e),
            )
            @test [e.k for e in ev1] == [3, 5]
            @test all(length(e.alphas) == e.k && length(e.betas) == e.k for e in ev1)
            @test basename(ev1[1].w_file) == "w_0003.bin"
            @test basename(ev1[2].w_file) == "w_0005.bin"
            @test !isfile(joinpath(ckpt_dir, "w_0003.bin"))
            @test isfile(joinpath(ckpt_dir, "w_0005.bin"))
            @test isfile(joinpath(ckpt_dir, "lanczos_state.bin"))

            # Simulate crash leaving stale future w_0008.bin before lanczos_state.bin was updated
            write(joinpath(ckpt_dir, "w_0008.bin"), UInt8[0xde, 0xad, 0xbe, 0xef])

            # Track per-step GPU free memory via on_step to confirm zero sawtooth VRAM drift
            step_free_bytes = Int[]
            step_events = Any[]
            res_resumed = task_lanczos(
                H_gpu, qp_gpu, alg_15, envs_gpu, envs_gpu;
                b0, expval = ev, store_basis = false, offload_basis = true,
                checkpoint_dir = ckpt_dir, checkpoint_every = 3,
                on_step = function (e)
                    CUDA.synchronize()
                    push!(step_free_bytes, Int(CUDA.free_memory()))
                    push!(step_events, (; k = e.k, alphas = e.alphas, betas = e.betas))
                end,
            )
            _assert_bit_exact(res_resumed, res_ram_15)
            @test length(step_free_bytes) == 10 # steps 6..15 only!
            @test all(length(e.alphas) == e.k && length(e.betas) == e.k for e in step_events)
            # No monotonic VRAM leak across steps 6..15 (free bytes at end within 64 MiB of step 6)
            @test step_free_bytes[1] - step_free_bytes[end] < 64 * 1024 * 1024
            # Stale w_0005.bin and w_0008.bin cleaned up after resume checkpoints
            w_files = filter(f -> startswith(f, "w_") && endswith(f, ".bin"), readdir(ckpt_dir))
            @test w_files == ["w_0015.bin"]

            # Fail closed on checkpoint_key mismatch and v_0001 mismatch on GPU
            @test_throws ArgumentError task_lanczos(
                H_gpu, qp_gpu, alg_15, envs_gpu, envs_gpu;
                b0, expval = ev, store_basis = false, offload_basis = true,
                checkpoint_dir = ckpt_dir, checkpoint_key = UInt64(99),
            )
            qp_neg = copy(qp_gpu)
            rmul!(qp_neg, -1.0f0)
            @test_throws ArgumentError task_lanczos(
                H_gpu, qp_neg, alg_15, envs_gpu, envs_gpu;
                b0, expval = ev, store_basis = false, offload_basis = true,
                checkpoint_dir = ckpt_dir,
            )

            # Second resume at k=15 executes zero steps and matches bit-for-bit
            step_count_done = Ref(0)
            res_done = task_lanczos(
                H_gpu, qp_gpu, alg_15, envs_gpu, envs_gpu;
                b0, expval = ev, store_basis = false, offload_basis = true,
                checkpoint_dir = ckpt_dir, checkpoint_every = 3,
                on_step = _ -> (step_count_done[] += 1),
            )
            @test step_count_done[] == 0
            _assert_bit_exact(res_done, res_ram_15)

            # Truncated resume (ckpt.k=15, krylovdim=1, store_basis=false) returns V[1] on GPU
            res_trunc = task_lanczos(
                H_gpu, qp_gpu, TaSK(; krylovdim = 1, tol = 1.0e-5, verbosity = 0), envs_gpu, envs_gpu;
                b0, expval = ev, store_basis = false, offload_basis = true,
                checkpoint_dir = ckpt_dir,
            )
            qp_norm_ref = copy(qp_gpu)
            rmul!(qp_norm_ref, inv(Float32(MPSKitTaSK._qp_norm(qp_norm_ref))))
            @test norm(res_trunc.phi0 - qp_norm_ref) < 1.0f-5
        end
    end

    @testset "GPU HostStagedBasisSpec through TaSK & TDVP" begin
        hs_spec = MPSKit.HostStagedBasisSpec(; threshold = 0)
        b_hs = KrylovKit.allocate_basis(hs_spec, qp_gpu, 20)
        @test !(b_hs isa KrylovKit.OrthonormalBasis)
        @test occursin("HostStagedBasis", string(nameof(typeof(b_hs))))

        alg_hs = TaSK(; krylovdim = 20, tol = 1.0e-5, verbosity = 0, basis = hs_spec)
        alg_def = TaSK(; krylovdim = 20, tol = 1.0e-5, verbosity = 0)
        let E_ref = MPSKit.effective_excitation_renormalization_energy(H_gpu, qp_gpu, envs_gpu, envs_gpu),
                H_eff = MPSKit.EffectiveExcitationHamiltonian(H_gpu, envs_gpu, envs_gpu, E_ref),
                backend_eff = MPSKitTaSK._effective_backend(alg_hs.backend, qp_gpu),
                op = MPSKitTaSK._ExcitationOp(H_eff, alg_hs.alg_environments, backend_eff)
            try
                iter_hs = KrylovKit.LanczosIterator(op, copy(qp_gpu), alg_hs.orth; basis = hs_spec, maxdim = 20)
                fact_hs = KrylovKit.initialize(iter_hs)
                @test !(fact_hs.V isa KrylovKit.OrthonormalBasis)
                @test occursin("HostStagedBasis", string(nameof(typeof(fact_hs.V))))
            finally
                MPSKit.release!(H_eff)
            end
        end

        res_def = task_lanczos(H_gpu, qp_gpu, alg_def, envs_gpu, envs_gpu; b0, expval = ev, store_basis = false)
        res_hs = task_lanczos(H_gpu, qp_gpu, alg_hs, envs_gpu, envs_gpu; b0, expval = ev, store_basis = false)
        @test res_hs.energies ≈ res_def.energies atol = 1.0f-4
        @test res_hs.weights ≈ res_def.weights atol = 1.0f-4
        @test diag(res_hs.T_kr) ≈ diag(res_def.T_kr) atol = 1.0f-4
        @test diag(res_hs.T_kr, 1) ≈ diag(res_def.T_kr, 1) atol = 1.0f-4

        tdvp_def = TDVP()
        tdvp_hs = TDVP(; integrator = KrylovKit.Lanczos(; basis = hs_spec))
        qp_t_def, _ = MPSKit.timestep(qp_gpu, H_gpu, 0.0f0, 0.05f0, tdvp_def; gs_envs = envs_gpu)
        qp_t_hs, _ = MPSKit.timestep(qp_gpu, H_gpu, 0.0f0, 0.05f0, tdvp_hs; gs_envs = envs_gpu)
        @test norm(qp_t_hs - qp_t_def) < 1.0f-4
    end

    @testset "Deterministic _free_qp_xs! on multi-site GPU QP" begin
        qp_big_L = 4
        H_big = heisenberg_XXX(ComplexF32, U1Irrep, FiniteChain(qp_big_L); spin = 1 // 2)
        ψ_big_cpu = FiniteMPS(
            (T, V) -> rand(rng, T, V), ComplexF32, qp_big_L, physicalspace(H_big, 1),
            U1Space(0 => 8, 1 // 2 => 8, -1 // 2 => 8, 1 => 4, -1 => 4),
        )
        gs_big = adapt(CuArray, ψ_big_cpu)
        qp_big = LeftGaugedQP(randn, gs_big, gs_big; sector = U1Irrep(0))
        if isdefined(MPSKit, :_free_temp_qp_xs!)
            nonempty = filter(x -> !isempty(x.data), qp_big.Xs)
            @test length(nonempty) >= 2
            total_bytes = sum(x -> length(x.data) * sizeof(eltype(x.data)), nonempty)
            rc = nonempty[1].data.data.rc
            @test all(x -> x.data.data.rc === rc, nonempty)
            @test rc.count[] == length(nonempty)
            CUDA.synchronize()
            used_before = CUDA.used_memory()
            MPSKitTaSK._free_qp_xs!(qp_big)
            CUDA.synchronize()
            used_after = CUDA.used_memory()
            @test all(x -> x.data.data.freed, nonempty)
            @test rc.count[] == 0
            if !ismissing(used_before) && !ismissing(used_after)
                @test Int(used_before) - Int(used_after) >= total_bytes
            end
            MPSKitTaSK._free_qp_xs!(qp_big)
        else
            # Fallback smoke check when running against an older MPSKit without `_free_temp_qp_xs!`.
            @test MPSKitTaSK._free_qp_xs!(qp_big) === nothing
        end
    end
end
