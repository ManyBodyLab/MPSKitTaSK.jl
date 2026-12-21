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
end
