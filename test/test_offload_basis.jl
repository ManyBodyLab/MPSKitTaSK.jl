using Test
using LinearAlgebra
using KrylovKit: KrylovKit
using VectorInterface: VectorInterface, inner
using MPSKit: MPSKit
using TensorKit: TensorKit, TensorMap, space
include("setup_models.jl")

# Minimal non-Array DenseVector wrapper simulating device-backed TensorMap storage on CPU,
# allowing us to test the real `!_is_host_qp` dispatch, H2D/D2H transfers, and single-buffer
# staging without requiring CUDA hardware.
struct _MockDeviceVector{T} <: DenseVector{T}
    data::Vector{T}
end

const _MOCK_D2H_COPIES = Ref(0)
const _MOCK_H2D_COPIES = Ref(0)
const _MOCK_DEV_ALLOCS = Ref(0)
const _MOCK_NORM_CALLS = Ref(0)

function _reset_mock_counters!()
    _MOCK_D2H_COPIES[] = 0
    _MOCK_H2D_COPIES[] = 0
    _MOCK_DEV_ALLOCS[] = 0
    _MOCK_NORM_CALLS[] = 0
    return nothing
end

Base.size(v::_MockDeviceVector) = size(v.data)
Base.IndexStyle(::Type{<:_MockDeviceVector}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(v::_MockDeviceVector, i::Int) = v.data[i]
Base.@propagate_inbounds Base.setindex!(v::_MockDeviceVector, x, i::Int) = (v.data[i] = x; v)
Base.strides(::_MockDeviceVector) = (1,)
Base.elsize(::Type{_MockDeviceVector{T}}) where {T} = sizeof(T)
Base.unsafe_convert(::Type{Ptr{T}}, v::_MockDeviceVector{T}) where {T} = Base.unsafe_convert(Ptr{T}, v.data)
Base.pointer(v::_MockDeviceVector) = pointer(v.data)
Base.pointer(v::_MockDeviceVector, i::Integer) = pointer(v.data, i)

function Base.similar(::_MockDeviceVector, ::Type{S}, dims::Dims{1}) where {S}
    _MOCK_DEV_ALLOCS[] += 1
    return _MockDeviceVector{S}(Vector{S}(undef, dims))
end
Base.similar(v::_MockDeviceVector, ::Type{S}, dims::Dims) where {S} = Array{S}(undef, dims)
Base.copy(v::_MockDeviceVector{T}) where {T} = (_MOCK_DEV_ALLOCS[] += 1; _MockDeviceVector{T}(copy(v.data)))
function _MockDeviceVector{T}(::UndefInitializer, n::Integer) where {T}
    _MOCK_DEV_ALLOCS[] += 1
    return _MockDeviceVector{T}(Vector{T}(undef, n))
end

function Base.copyto!(dst::Vector{T}, src::_MockDeviceVector{T}) where {T}
    _MOCK_D2H_COPIES[] += 1
    copyto!(dst, src.data)
    return dst
end
function Base.copyto!(dst::_MockDeviceVector{T}, src::Vector{T}) where {T}
    _MOCK_H2D_COPIES[] += 1
    copyto!(dst.data, src)
    return dst
end
function Base.copyto!(dst::_MockDeviceVector{T}, src::_MockDeviceVector{T}) where {T}
    copyto!(dst.data, src.data)
    return dst
end

TensorKit.similarstoragetype(::Type{<:_MockDeviceVector}, ::Type{S}) where {S <: Number} = _MockDeviceVector{S}

if isdefined(MPSKit, :_tensor_norm2_f64)
    function MPSKit._tensor_norm2_f64(
            t::TensorMap{T, S, N₁, N₂, _MockDeviceVector{T}}
        ) where {T <: Number, S <: TensorKit.ElementarySpace, N₁, N₂}
        _MOCK_NORM_CALLS[] += 1
        return MPSKit._tensor_norm2_f64(TensorMap{T}(t.data.data, space(t)))
    end
end
function LinearAlgebra.norm(
        t::TensorMap{T, S, N₁, N₂, _MockDeviceVector{T}}, p::Real = 2
    ) where {T <: Number, S <: TensorKit.ElementarySpace, N₁, N₂}
    _MOCK_NORM_CALLS[] += 1
    return LinearAlgebra.norm(TensorMap{T}(t.data.data, space(t)), p)
end

_mock_tm_type(::Type{<:TensorMap{T, S, N₁, N₂}}) where {T, S, N₁, N₂} = TensorMap{T, S, N₁, N₂, _MockDeviceVector{T}}
function _to_mock_device(t::TensorMap{T}) where {T}
    return TensorMap{T}(_MockDeviceVector{T}(copy(t.data)), space(t))
end
_to_mock_device(::Missing) = missing
function _to_mock_device(mps::MPSKit.FiniteMPS{A, B}) where {A, B}
    TA = _mock_tm_type(A)
    TB = _mock_tm_type(B)
    ALs = map!(_to_mock_device, Vector{Union{Missing, TA}}(undef, length(mps.ALs)), mps.ALs)
    ARs = map!(_to_mock_device, Vector{Union{Missing, TA}}(undef, length(mps.ARs)), mps.ARs)
    ACs = map!(_to_mock_device, Vector{Union{Missing, TA}}(undef, length(mps.ACs)), mps.ACs)
    Cs = map!(_to_mock_device, Vector{Union{Missing, TB}}(undef, length(mps.Cs)), mps.Cs)
    return MPSKit.FiniteMPS{TA, TB}(ALs, ARs, ACs, Cs)
end
function _to_mock_device(qp::MPSKit.LeftGaugedQP)
    lgs_d = _to_mock_device(qp.left_gs)
    rgs_d = qp.right_gs === qp.left_gs ? lgs_d : _to_mock_device(qp.right_gs)
    return MPSKit.LeftGaugedQP(lgs_d, rgs_d, map(_to_mock_device, qp.VLs), map(_to_mock_device, qp.Xs), qp.momentum)
end
function _to_mock_device(qp::MPSKit.RightGaugedQP)
    lgs_d = _to_mock_device(qp.left_gs)
    rgs_d = qp.right_gs === qp.left_gs ? lgs_d : _to_mock_device(qp.right_gs)
    return MPSKit.RightGaugedQP(lgs_d, rgs_d, map(_to_mock_device, qp.Xs), map(_to_mock_device, qp.VRs), qp.momentum)
end

struct _UnsupportedOrth <: KrylovKit.Orthogonalizer end

struct _MockDeviceOp{O, Q}
    inner_op::O
    host_template::Q
end
function (m::_MockDeviceOp)(x::MPSKit.LeftGaugedQP)
    # Run the real CPU excitation operator on host-copied Xs and return a coherent mock-device QP.
    host_qp = MPSKitTaSK._wrap_host_qp(m.host_template, [copy(t.data.data) for t in x.Xs])
    y_host = m.inner_op(host_qp)
    return MPSKit.LeftGaugedQP(x.left_gs, x.right_gs, x.VLs, map(_to_mock_device, y_host.Xs), x.momentum)
end

function _assert_task_parity(res_a::TaSKResult, res_b::TaSKResult; atol = 1.0e-12)
    @test length(res_a.energies) == length(res_b.energies)
    @test res_a.b0^2 ≈ res_b.b0^2 atol = atol
    @test res_a.expval ≈ res_b.expval atol = atol
    @test diag(res_a.T_kr) ≈ diag(res_b.T_kr) atol = atol
    if length(res_a.energies) > 1
        @test diag(res_a.T_kr, 1) ≈ diag(res_b.T_kr, 1) atol = atol
    end
    @test res_a.energies ≈ res_b.energies atol = atol
    @test res_a.weights ≈ res_b.weights atol = atol
    return nothing
end

@testset "offload_basis" begin
    H_su2, gs_su2, envs_su2 = finite_heisenberg(SU2Irrep)
    S_su2, = spin_probe(SU2Irrep; spin = 1 // 2)
    L = length(gs_su2)
    k = 2π / L
    alg = TaSK(; krylovdim = 20, verbosity = 0)
    qp_su2, b0_su2, ev_su2 = project_tangent(S_su2, gs_su2, k)

    @testset "Host fallback & public API forwarding" begin
        @test MPSKitTaSK._is_host_qp(qp_su2)

        res_ref = task_lanczos(H_su2, qp_su2, alg, envs_su2, envs_su2; b0 = b0_su2, expval = ev_su2, store_basis = true)
        res_off_store = task_lanczos(
            H_su2, qp_su2, alg, envs_su2, envs_su2;
            b0 = b0_su2, expval = ev_su2, store_basis = true, offload_basis = true
        )
        res_off_nostore = task_lanczos(
            H_su2, qp_su2, alg, envs_su2, envs_su2;
            b0 = b0_su2, expval = ev_su2, store_basis = false, offload_basis = true
        )
        _assert_task_parity(res_off_store, res_ref)
        _assert_task_parity(res_off_nostore, res_ref)
        @test length(res_off_store.basis) == length(res_ref.basis)
        @test isempty(res_off_nostore.basis)

        # task_spectrum, broadened task_spectrum, task_lanczos, dynamical_structure_factor, excitations, dynamical_correlator
        ω_grid = collect(range(-0.5, 4.0; length = 60))
        res_spec_ref = task_spectrum(H_su2, S_su2, gs_su2, k, alg; envs = envs_su2)
        res_spec_off = task_spectrum(H_su2, S_su2, gs_su2, k, alg; envs = envs_su2, offload_basis = true)
        _assert_task_parity(res_spec_off, res_spec_ref)

        res_l_off = task_lanczos(S_su2, gs_su2, H_su2, k; alg, envs = envs_su2, offload_basis = true)
        _assert_task_parity(res_l_off, res_spec_ref)

        spec_ref = task_spectrum(S_su2, gs_su2, H_su2, ω_grid; momentum = k, alg, envs = envs_su2, broadening = :gaussian, sigma = 0.1)
        spec_off = task_spectrum(S_su2, gs_su2, H_su2, ω_grid; momentum = k, alg, envs = envs_su2, broadening = :gaussian, sigma = 0.1, offload_basis = true)
        @test spec_off.S_ω ≈ spec_ref.S_ω atol = 1.0e-12

        ks = [0.0, k, π]
        dsf_ref = dynamical_structure_factor(S_su2, gs_su2, H_su2, ks, ω_grid, alg; envs = envs_su2, broadening = :gaussian, sigma = 0.1)
        dsf_off = dynamical_structure_factor(S_su2, gs_su2, H_su2, ks, ω_grid, alg; envs = envs_su2, broadening = :gaussian, sigma = 0.1, offload_basis = true)
        @test dsf_off.S_kw ≈ dsf_ref.S_kw atol = 1.0e-12

        exc_off = MPSKit.excitations(H_su2, alg, S_su2, gs_su2, envs_su2; momentum = k, offload_basis = true)
        _assert_task_parity(exc_off, res_spec_ref)

        dc_off = dynamical_correlator(H_su2, S_su2, gs_su2, alg; momentum = k, envs = envs_su2, ω_grid, broadening = :gaussian, σ = 0.1, offload_basis = true)
        @test dc_off.S_ω ≈ spec_ref.S_ω atol = 1.0e-12
    end

    @testset "Offloaded Lanczos parity across all orthogonalizers" begin
        E = MPSKit.effective_excitation_renormalization_energy(H_su2, qp_su2, envs_su2, envs_su2)
        H_eff = MPSKit.EffectiveExcitationHamiltonian(H_su2, envs_su2, envs_su2, E)
        op = MPSKitTaSK._ExcitationOp(H_eff, alg.alg_environments, MPSKitTaSK._effective_backend(alg.backend, qp_su2))

        orths = (
            KrylovKit.ModifiedGramSchmidt2(),
            KrylovKit.ModifiedGramSchmidt(),
            KrylovKit.ClassicalGramSchmidt2(),
            KrylovKit.ClassicalGramSchmidt(),
            KrylovKit.ModifiedGramSchmidtIR(),
            KrylovKit.ClassicalGramSchmidtIR(),
        )

        @testset "$(typeof(orth))" for orth in orths
            alg_o = TaSK(; krylovdim = 15, tol = 1.0e-12, verbosity = 0, orth = orth)
            res_ref = task_lanczos(H_su2, qp_su2, alg_o, envs_su2, envs_su2; b0 = b0_su2, expval = ev_su2, store_basis = true)

            phi_in = copy(qp_su2)
            n0 = MPSKitTaSK._qp_norm(phi_in)
            phi_norm = copy(phi_in)
            rmul!(phi_norm, inv(n0))

            res_off_store = MPSKitTaSK._task_lanczos_offloaded(
                op, copy(phi_norm), alg_o, alg_o.tol, b0_su2 * n0, ComplexF64(ev_su2), true
            )
            res_off_nostore = MPSKitTaSK._task_lanczos_offloaded(
                op, copy(phi_norm), alg_o, alg_o.tol, b0_su2 * n0, ComplexF64(ev_su2), false
            )

            _assert_task_parity(res_off_store, res_ref; atol = 1.0e-12)
            _assert_task_parity(res_off_nostore, res_ref; atol = 1.0e-12)
            @test length(res_off_store.basis) == length(res_ref.basis)
            @test isempty(res_off_nostore.basis)
            @test norm(res_off_store.phi0 - res_ref.phi0) < 1.0e-12
            @test norm(res_off_nostore.phi0 - res_ref.phi0) < 1.0e-12

            if orth isa KrylovKit.Reorthogonalizer
                m = length(res_off_store.basis)
                G = [inner(res_off_store.basis[i], res_off_store.basis[j]) for i in 1:m, j in 1:m]
                @test norm(G - I) < 1.0e-11
                @test norm(task_time_evolve(res_off_store, 0.7) - task_time_evolve(res_ref, 0.7)) < 1.0e-10
            end
        end
    end

    @testset "Symmetries, Float32, real-to-complex promotion, and edge cases" begin
        @testset "$symmetry" for symmetry in (Trivial, U1Irrep)
            H = heisenberg_XXX(ComplexF64, symmetry, FiniteChain(4); spin = 1 // 2)
            V = symmetry === Trivial ? ℂ^4 : U1Space(0 => 2, 1 // 2 => 2, -1 // 2 => 2, 1 => 1, -1 => 1)
            gs = FiniteMPS(rand, ComplexF64, 4, physicalspace(H, 1), V)
            normalize!(gs)
            envs = MPSKit.environments(gs, H, gs)
            O, = spin_probe(symmetry; spin = 1 // 2)
            qp, b0, ev = project_tangent(O, gs, 2π / 4)
            alg_s = TaSK(; krylovdim = 10, verbosity = 0)
            res_ref = task_lanczos(H, qp, alg_s, envs, envs; b0, expval = ev, store_basis = true)

            E = MPSKit.effective_excitation_renormalization_energy(H, qp, envs, envs)
            H_eff = MPSKit.EffectiveExcitationHamiltonian(H, envs, envs, E)
            op = MPSKitTaSK._ExcitationOp(H_eff, alg_s.alg_environments, MPSKitTaSK._effective_backend(alg_s.backend, qp))
            n0 = MPSKitTaSK._qp_norm(qp)
            phi_norm = rmul!(copy(qp), inv(n0))

            res_off = MPSKitTaSK._task_lanczos_offloaded(op, phi_norm, alg_s, alg_s.tol, b0 * n0, ComplexF64(ev), true)
            _assert_task_parity(res_off, res_ref; atol = 1.0e-12)
        end

        @testset "krylovdim = 1, krylovdim = 2, early breakdown, and verbosity = 3" begin
            H4 = heisenberg_XXX(ComplexF64, Trivial, FiniteChain(4); spin = 1 // 2)
            gs4 = FiniteMPS(rand, ComplexF64, 4, physicalspace(H4, 1), ℂ^2)
            normalize!(gs4)
            envs4 = MPSKit.environments(gs4, H4, gs4)
            S4, = spin_probe(Trivial; spin = 1 // 2)
            qp4, b0_4, ev_4 = project_tangent(S4, 2, gs4)
            E4 = MPSKit.effective_excitation_renormalization_energy(H4, qp4, envs4, envs4)
            H_eff4 = MPSKit.EffectiveExcitationHamiltonian(H4, envs4, envs4, E4)
            n0_4 = MPSKitTaSK._qp_norm(qp4)
            phi_norm4 = rmul!(copy(qp4), inv(n0_4))

            for kdim in (1, 2, 40)
                alg_k = TaSK(; krylovdim = kdim, tol = 1.0e-12, verbosity = kdim == 2 ? 3 : 0)
                op4 = MPSKitTaSK._ExcitationOp(H_eff4, alg_k.alg_environments, MPSKitTaSK._effective_backend(alg_k.backend, qp4))
                res_ref = task_lanczos(H4, qp4, alg_k, envs4, envs4; b0 = b0_4, expval = ev_4, store_basis = true)
                for sb in (true, false)
                    res_off = MPSKitTaSK._task_lanczos_offloaded(
                        op4, copy(phi_norm4), alg_k, alg_k.tol, b0_4 * n0_4, ComplexF64(ev_4), sb
                    )
                    _assert_task_parity(res_off, res_ref; atol = 1.0e-11)
                    @test (sb ? length(res_off.basis) == length(res_ref.energies) : isempty(res_off.basis))
                    @test norm(res_off.phi0 - res_ref.phi0) < 1.0e-12
                end
                if kdim == 40
                    # Full tangent space on L=4, χ=2 is smaller than 40, confirming breakdown stops early.
                    @test length(res_ref.energies) < 40
                end
            end
        end

        @testset "Real phi0 with complex operator promotion" begin
            H_r = heisenberg_XXX(Float64, Trivial, FiniteChain(4); spin = 1 // 2)
            gs_r = FiniteMPS(rand, Float64, 4, physicalspace(H_r, 1), ℂ^2)
            normalize!(gs_r)
            H_c = complex(H_r)
            gs_c = complex(gs_r)
            envs_c = MPSKit.environments(gs_c, H_c, gs_c)
            qp_r, b0_r, ev_r = project_tangent(S_z(Float64, Trivial; spin = 1 // 2), 2, gs_r)
            @test scalartype(qp_r) === Float64
            qp_c_tpl = MPSKit.LeftGaugedQP(zero, gs_c, gs_c; sector = one(Trivial))
            E_c = MPSKit.effective_excitation_renormalization_energy(H_c, qp_c_tpl, envs_c, envs_c)
            H_eff_c = MPSKit.EffectiveExcitationHamiltonian(H_c, envs_c, envs_c, E_c)
            alg_m = TaSK(; krylovdim = 6, verbosity = 0)
            op_c = MPSKitTaSK._ExcitationOp(H_eff_c, alg_m.alg_environments, MPSKitTaSK._effective_backend(alg_m.backend, gs_c))
            # Wrapper that accepts real or complex QP and returns complex QP (exercising step-1 promotion).
            op_prom = function (x::MPSKit.QP)
                if scalartype(x) <: Real
                    xc = MPSKit.LeftGaugedQP(
                        qp_c_tpl.left_gs, qp_c_tpl.right_gs, qp_c_tpl.VLs,
                        [TensorMap{ComplexF64}(ComplexF64.(t.data), space(t)) for t in x.Xs], x.momentum
                    )
                    return op_c(xc)
                end
                return op_c(x)
            end
            n0_m = MPSKitTaSK._qp_norm(qp_r)
            phi_norm_r = rmul!(copy(qp_r), inv(n0_m))
            phi_norm_c = MPSKit.LeftGaugedQP(
                qp_c_tpl.left_gs, qp_c_tpl.right_gs, qp_c_tpl.VLs,
                [TensorMap{ComplexF64}(ComplexF64.(t.data), space(t)) for t in phi_norm_r.Xs], phi_norm_r.momentum
            )
            res_ref = task_lanczos(H_c, phi_norm_c, alg_m, envs_c, envs_c; b0 = b0_r * n0_m, expval = ev_r, store_basis = true)
            res_off = MPSKitTaSK._task_lanczos_offloaded(op_prom, copy(phi_norm_r), alg_m, alg_m.tol, b0_r * n0_m, ComplexF64(ev_r), true)
            @test scalartype(res_off.phi0) === ComplexF64
            _assert_task_parity(res_off, res_ref; atol = 1.0e-11)
        end

        @testset "Float32 / ComplexF32 precision preservation" begin
            H32 = heisenberg_XXX(ComplexF32, Trivial, FiniteChain(4); spin = 1 // 2)
            gs32 = FiniteMPS(rand, ComplexF32, 4, physicalspace(H32, 1), ℂ^4)
            normalize!(gs32)
            envs32 = MPSKit.environments(gs32, H32, gs32)
            qp32, b0_32, ev_32 = project_tangent(S_z(ComplexF32, Trivial; spin = 1 // 2), 2, gs32)
            alg32 = TaSK(; krylovdim = 8, tol = 1.0e-5, verbosity = 0)
            res_ref = task_lanczos(H32, qp32, alg32, envs32, envs32; b0 = b0_32, expval = ev_32, store_basis = true)
            E32 = MPSKit.effective_excitation_renormalization_energy(H32, qp32, envs32, envs32)
            H_eff32 = MPSKit.EffectiveExcitationHamiltonian(H32, envs32, envs32, E32)
            op32 = MPSKitTaSK._ExcitationOp(H_eff32, alg32.alg_environments, MPSKitTaSK._effective_backend(alg32.backend, qp32))
            tol_eff32 = max(alg32.tol, Float64(eps(Float32)^(3 / 4)))
            n0_32 = MPSKitTaSK._qp_norm(qp32)
            phi_norm32 = rmul!(copy(qp32), inv(Float32(n0_32)))
            res_off = MPSKitTaSK._task_lanczos_offloaded(op32, phi_norm32, alg32, tol_eff32, Float32(b0_32 * n0_32), ComplexF32(ev_32), true)
            @test eltype(res_off.energies) === Float32
            @test eltype(res_off.weights) === Float32
            @test scalartype(res_off.phi0) === ComplexF32
            _assert_task_parity(res_off, res_ref; atol = 1.0f-4)
            @test pole_moments(res_off, 2) ≈ pole_moments(res_ref, 2) rtol = 1.0f-4
        end

        @testset "Validation errors, scale-invariant Hermiticity, and zero Core.Box" begin
            alg_bad = TaSK(; krylovdim = 5, orth = _UnsupportedOrth(), verbosity = 0)
            E = MPSKit.effective_excitation_renormalization_energy(H_su2, qp_su2, envs_su2, envs_su2)
            H_eff = MPSKit.EffectiveExcitationHamiltonian(H_su2, envs_su2, envs_su2, E)
            op = MPSKitTaSK._ExcitationOp(H_eff, alg_bad.alg_environments, MPSKitTaSK._effective_backend(alg_bad.backend, qp_su2))
            @test_throws ArgumentError MPSKitTaSK._task_lanczos_offloaded(op, copy(qp_su2), alg_bad, 1.0e-12, 1.0, 0.0im, false)

            non_herm_op = x -> 1.0im * x
            @test_throws ErrorException MPSKitTaSK._task_lanczos_offloaded(
                non_herm_op, copy(qp_su2), TaSK(; krylovdim = 4, verbosity = 0), 1.0e-12, 1.0, 0.0im, false
            )

            # Scale-invariant Hermiticity guard: large energy scales (1e16, 1e20), zero diagonal, and exact zero op.
            n0_h = MPSKitTaSK._qp_norm(qp_su2)
            phi_norm_h = rmul!(copy(qp_su2), inv(n0_h))
            alg_sc = TaSK(; krylovdim = 6, verbosity = 0)
            res_base = MPSKitTaSK._task_lanczos_offloaded(op, copy(phi_norm_h), alg_sc, alg_sc.tol, 1.0, 0.0im, false)
            for s in (1.0e16, 1.0e20)
                scaled_op = x -> s * op(x)
                res_sc = MPSKitTaSK._task_lanczos_offloaded(
                    scaled_op, copy(phi_norm_h), alg_sc, alg_sc.tol * s, 1.0, 0.0im, false
                )
                @test res_sc.energies ./ s ≈ res_base.energies rtol = 1.0e-11
                @test res_sc.weights ≈ res_base.weights atol = 1.0e-11
            end
            # Zero diagonal (real(α) == 0) with huge off-diagonal scale 1e20 + tiny O(eps * 1e20) imaginary noise
            α0 = real(inner(phi_norm_h, op(phi_norm_h)))
            shifted_op = x -> 1.0e20 * (op(x) - α0 * x)
            res_shift = MPSKitTaSK._task_lanczos_offloaded(
                shifted_op, copy(phi_norm_h), alg_sc, alg_sc.tol * 1.0e20, 1.0, 0.0im, false
            )
            @test (res_shift.energies ./ 1.0e20) .+ α0 ≈ res_base.energies rtol = 1.0e-11
            # Exact zero Hermitian operator (n == 0)
            zero_op = x -> 0.0 * x
            res_zop = MPSKitTaSK._task_lanczos_offloaded(zero_op, copy(phi_norm_h), alg_sc, alg_sc.tol, 1.0, 0.0im, false)
            @test length(res_zop.energies) == 1 && res_zop.energies[1] == 0.0

            # Zero Core.Box in _task_lanczos_offloaded and _run_lanczos_offloaded_loop!
            ci_off = only(
                code_typed(
                    MPSKitTaSK._task_lanczos_offloaded,
                    (typeof(op), typeof(phi_norm_h), typeof(alg_sc), Float64, Float64, ComplexF64, Bool),
                )
            )
            @test !any(t -> t === Core.Box, ci_off.first.slottypes)
            @test !any(s -> s isa Expr && any(a -> a === Core.Box, s.args), ci_off.first.code)
            ci_loop = only(
                code_typed(
                    MPSKitTaSK._run_lanczos_offloaded_loop!,
                    (
                        typeof(op), typeof(phi_norm_h), typeof(phi_norm_h), Float64,
                        Vector{Float64}, Vector{Float64}, Vector{Vector{Vector{ComplexF64}}},
                        Vector{Vector{ComplexF64}}, Vector{ComplexF64}, typeof(alg_sc), Float64,
                        MPSKitTaSK._MGSStyle, Bool,
                    ),
                )
            )
            @test !any(t -> t === Core.Box, ci_loop.first.slottypes)
            @test !any(s -> s isa Expr && any(a -> a === Core.Box, s.args), ci_loop.first.code)
        end
    end

    @testset "Mock non-Array device storage exercises real offload dispatch & single q_dev staging" begin
        alg_d = TaSK(; krylovdim = 8, tol = 1.0e-12, verbosity = 0)
        res_cpu = task_lanczos(H_su2, qp_su2, alg_d, envs_su2, envs_su2; b0 = b0_su2, expval = ev_su2, store_basis = true)

        qp_dev = _to_mock_device(qp_su2)
        @test !MPSKitTaSK._is_host_array(first(qp_dev.Xs).data)
        @test !MPSKitTaSK._is_host_qp(qp_dev)

        # Verify RightGaugedQP coherent host template + indexing
        rg_host = MPSKit.RightGaugedQP(zero, gs_su2, gs_su2; sector = first(sectors(MPSKit.auxiliaryspace(qp_su2))))
        for (dst, src) in zip(rg_host.Xs, qp_su2.Xs)
            dim(space(dst)) == dim(space(src)) && copyto!(dst.data, src.data)
        end
        rg_dev = _to_mock_device(rg_host)
        @test !MPSKitTaSK._is_host_qp(rg_dev)
        @test !MPSKitTaSK._is_host_array(first(rg_dev.VRs).data)
        rg_tpl = MPSKitTaSK._to_host_template(rg_dev)
        rg_rewrapped = MPSKitTaSK._wrap_host_qp(rg_tpl, MPSKitTaSK._offload_xs_to_host(rg_dev))
        @test rg_rewrapped isa MPSKit.RightGaugedQP
        @test MPSKitTaSK._is_host_qp(rg_rewrapped)
        @test MPSKitTaSK._is_host_array(first(rg_rewrapped.VRs).data)
        @test MPSKitTaSK._is_host_array(MPSKitTaSK._ref_tensor(rg_rewrapped.left_gs).data)
        @test !MPSKit.istopological(rg_rewrapped)
        @test MPSKitTaSK._is_host_array(rg_rewrapped[1].data)

        # Run through _task_lanczos_offloaded with _MockDeviceOp wrapping real EffectiveExcitationHamiltonian
        E_d = MPSKit.effective_excitation_renormalization_energy(H_su2, qp_su2, envs_su2, envs_su2)
        H_eff_d = MPSKit.EffectiveExcitationHamiltonian(H_su2, envs_su2, envs_su2, E_d)
        op_cpu = MPSKitTaSK._ExcitationOp(H_eff_d, alg_d.alg_environments, MPSKitTaSK._effective_backend(alg_d.backend, qp_su2))
        op_dev = _MockDeviceOp(op_cpu, qp_su2)

        n0_d = MPSKitTaSK._qp_norm(qp_dev)
        phi_norm_d = rmul!(copy(qp_dev), inv(n0_d))

        # store_basis = false: basis empty, phi0 stays device-backed, transient q_dev staged per step & freed before op(v)
        _reset_mock_counters!()
        res_dev_nostore = MPSKitTaSK._task_lanczos_offloaded(
            op_dev, copy(phi_norm_d), alg_d, alg_d.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false
        )
        k_steps = length(res_dev_nostore.energies)
        n_sites = length(qp_dev.Xs)
        _assert_task_parity(res_dev_nostore, res_cpu; atol = 1.0e-12)
        @test isempty(res_dev_nostore.basis)
        @test !MPSKitTaSK._is_host_qp(res_dev_nostore.phi0)
        @test _MOCK_D2H_COPIES[] == k_steps * n_sites
        # H2D copies per step k >= 2:
        #   - 1 stage of V[k-1] for the 3-term recurrence
        #   - for k == 2, MGS2 reuses q_dev directly (0 extra stages); for k >= 3, MGS2 stages V[1..k-1]
        #   - plus 1 final stage of V[1] into v_final when k_steps >= 2
        expected_h2d_reorth = (k_steps >= 2 ? (k_steps - 1) : 0) +
            (k_steps >= 3 ? div((k_steps - 1) * k_steps, 2) - 1 : 0)
        expected_h2d = (expected_h2d_reorth + (k_steps >= 2 ? 1 : 0)) * n_sites
        @test _MOCK_H2D_COPIES[] == expected_h2d
        # Device allocations: 1 copy of phi_norm_d + k_steps op_dev outputs + (k_steps - 1) transient q_dev buffers
        @test _MOCK_DEV_ALLOCS[] <= (1 + k_steps + max(0, k_steps - 1)) * n_sites
        # Exactly 1 norm reduction for β₀ + 1 per Lanczos step (no redundant pre-reorth norm for MGS2)
        @test _MOCK_NORM_CALLS[] == (1 + k_steps) * n_sites

        # Verify exact single-norm-per-step count across CGS2, MGS, CGS (and pre+post for MGSIR)
        for orth_chk in (
                KrylovKit.ClassicalGramSchmidt2(),
                KrylovKit.ModifiedGramSchmidt(),
                KrylovKit.ClassicalGramSchmidt(),
            )
            alg_chk = TaSK(; krylovdim = 6, tol = 1.0e-12, verbosity = 0, orth = orth_chk)
            _reset_mock_counters!()
            res_chk = MPSKitTaSK._task_lanczos_offloaded(
                op_dev, copy(phi_norm_d), alg_chk, alg_chk.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false
            )
            k_chk = length(res_chk.energies)
            @test _MOCK_NORM_CALLS[] == (1 + k_chk) * n_sites
        end
        alg_ir = TaSK(; krylovdim = 6, tol = 1.0e-12, verbosity = 0, orth = KrylovKit.ModifiedGramSchmidtIR())
        _reset_mock_counters!()
        res_ir = MPSKitTaSK._task_lanczos_offloaded(
            op_dev, copy(phi_norm_d), alg_ir, alg_ir.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false
        )
        @test _MOCK_NORM_CALLS[] >= (2 + length(res_ir.energies)) * n_sites

        # store_basis = true: basis and phi0 are coherent host-backed QPs sharing one host gs/VLs template
        _reset_mock_counters!()
        res_dev_store = MPSKitTaSK._task_lanczos_offloaded(
            op_dev, copy(phi_norm_d), alg_d, alg_d.tol, b0_su2 * n0_d, ComplexF64(ev_su2), true
        )
        _assert_task_parity(res_dev_store, res_cpu; atol = 1.0e-12)
        @test length(res_dev_store.basis) == k_steps
        @test MPSKitTaSK._is_host_qp(res_dev_store.phi0)
        @test all(MPSKitTaSK._is_host_qp, res_dev_store.basis)
        # Coherent host storage on left_gs, right_gs, VLs, and single shared template across all K basis vectors
        @test MPSKitTaSK._is_host_array(first(res_dev_store.phi0.VLs).data)
        @test MPSKitTaSK._is_host_array(MPSKitTaSK._ref_tensor(res_dev_store.phi0.left_gs).data)
        @test !MPSKit.istopological(res_dev_store.phi0)
        @test all(b -> b.left_gs === res_dev_store.phi0.left_gs && b.VLs === res_dev_store.phi0.VLs, res_dev_store.basis)
        # Indexing `qp[1]` (`VL * X`) works coherently on host without mixed storage
        @test norm(res_dev_store.phi0[1] - res_cpu.phi0[1]) < 1.0e-12
        @test norm(res_dev_store.basis[end][1] - res_cpu.basis[end][1]) < 1.0e-11
        # D2H copies = k_steps * n_sites (Xs) + ONE template conversion (VLs + non-missing gs tensors, independent of k_steps)
        n_gs_tensors = count(!ismissing, qp_dev.left_gs.ALs) + count(!ismissing, qp_dev.left_gs.ARs) +
            count(!ismissing, qp_dev.left_gs.ACs) + count(!ismissing, qp_dev.left_gs.Cs)
        @test _MOCK_D2H_COPIES[] == (k_steps + 1) * n_sites + n_gs_tensors
        @test _MOCK_H2D_COPIES[] == expected_h2d_reorth * n_sites
        # Time evolution + indexing work directly on host-offloaded basis in CPU RAM
        ϕt_off = task_time_evolve(res_dev_store, 0.5)
        ϕt_cpu = task_time_evolve(res_cpu, 0.5)
        @test MPSKitTaSK._is_host_qp(ϕt_off)
        @test norm(ϕt_off - ϕt_cpu) < 1.0e-10
        @test norm(ϕt_off[1] - ϕt_cpu[1]) < 1.0e-10

        # Zero-norm device QP early return through public task_lanczos(..., offload_basis = true)
        qp_zero_dev = _to_mock_device(MPSKit.LeftGaugedQP(zero, gs_su2, gs_su2; sector = one(SU2Irrep)))
        res_z_store = task_lanczos(H_su2, qp_zero_dev, alg_d, envs_su2, envs_su2; store_basis = true, offload_basis = true)
        @test isempty(res_z_store.energies)
        @test length(res_z_store.basis) == 1
        @test MPSKitTaSK._is_host_qp(res_z_store.phi0)
        @test MPSKitTaSK._is_host_qp(res_z_store.basis[1])
        @test MPSKitTaSK._is_host_array(res_z_store.phi0[1].data)

        res_z_nostore = task_lanczos(H_su2, qp_zero_dev, alg_d, envs_su2, envs_su2; store_basis = false, offload_basis = true)
        @test isempty(res_z_nostore.energies)
        @test isempty(res_z_nostore.basis)
        @test !MPSKitTaSK._is_host_qp(res_z_nostore.phi0)

        # reuse_phi0 = false preserves caller's phi0; reuse_phi0 = true matches numerically without extra copy
        qp_preserve = copy(qp_su2)
        rmul!(qp_preserve, 2.5)
        qp_snap = copy(qp_preserve)
        res_keep = task_lanczos(H_su2, qp_preserve, alg_d, envs_su2, envs_su2; store_basis = false, reuse_phi0 = false)
        @test norm(qp_preserve - qp_snap) == 0.0
        qp_reuse = copy(qp_snap)
        res_reuse = task_lanczos(H_su2, qp_reuse, alg_d, envs_su2, envs_su2; store_basis = false, reuse_phi0 = true)
        _assert_task_parity(res_reuse, res_keep; atol = 1.0e-12)
        # Mock device reuse_phi0 = true avoids the initial copy(phi0) allocation
        _reset_mock_counters!()
        qp_dev_reuse = copy(phi_norm_d)
        _reset_mock_counters!()
        res_dev_reuse = MPSKitTaSK._task_lanczos_offloaded(
            op_dev, qp_dev_reuse, alg_d, alg_d.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false
        )
        _assert_task_parity(res_dev_reuse, res_cpu; atol = 1.0e-12)
        @test _MOCK_DEV_ALLOCS[] <= (k_steps + max(0, k_steps - 1)) * n_sites
    end
end
