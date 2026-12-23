using Test
using LinearAlgebra
using Random: MersenneTwister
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

            # Zero Core.Box in _task_lanczos_offloaded, _task_lanczos_offloaded_core, and _run_lanczos_offloaded_loop!
            ci_off = only(
                code_typed(
                    MPSKitTaSK._task_lanczos_offloaded,
                    (typeof(op), typeof(phi_norm_h), typeof(alg_sc), Float64, Float64, ComplexF64, Bool),
                )
            )
            @test !any(t -> t === Core.Box, ci_off.first.slottypes)
            @test !any(s -> s isa Expr && any(a -> a === Core.Box, s.args), ci_off.first.code)
            ci_loop_ram = only(
                code_typed(
                    MPSKitTaSK._run_lanczos_offloaded_loop!,
                    (
                        typeof(op), typeof(phi_norm_h), typeof(phi_norm_h), Float64,
                        Vector{Float64}, Vector{Float64}, Vector{Vector{Vector{ComplexF64}}},
                        Nothing, Vector{Vector{ComplexF64}}, Vector{ComplexF64}, typeof(alg_sc), Float64,
                        MPSKitTaSK._MGSStyle, Bool, Nothing, Nothing, Nothing, Int, UInt64, Nothing, Int,
                        Vector{Int}, Bool, Float64, ComplexF64,
                    ),
                )
            )
            @test !any(t -> t === Core.Box, ci_loop_ram.first.slottypes)
            @test !any(s -> s isa Expr && any(a -> a === Core.Box, s.args), ci_loop_ram.first.code)
            ci_loop_disk = only(
                code_typed(
                    MPSKitTaSK._run_lanczos_offloaded_loop!,
                    (
                        typeof(op), typeof(phi_norm_h), typeof(phi_norm_h), Float64,
                        Vector{Float64}, Vector{Float64}, MPSKitTaSK._DiskBasisStore{ComplexF64},
                        Vector{Vector{ComplexF64}}, Nothing, Vector{ComplexF64}, typeof(alg_sc), Float64,
                        MPSKitTaSK._MGSStyle, Bool, String, Nothing, String, Int, UInt64, Nothing, Int,
                        Vector{Int}, Bool, Float64, ComplexF64,
                    ),
                )
            )
            @test !any(t -> t === Core.Box, ci_loop_disk.first.slottypes)
            @test !any(s -> s isa Expr && any(a -> a === Core.Box, s.args), ci_loop_disk.first.code)
            ci_core_disk = only(
                code_typed(
                    MPSKitTaSK._task_lanczos_offloaded_core,
                    (
                        typeof(op), typeof(phi_norm_h), typeof(phi_norm_h), Float64,
                        Vector{Float64}, Vector{Float64}, MPSKitTaSK._DiskBasisStore{ComplexF64},
                        Vector{Vector{ComplexF64}}, Nothing, typeof(alg_sc), Float64,
                        MPSKitTaSK._MGSStyle, Bool, Float64, ComplexF64, Bool,
                        String, Nothing, String, Int, UInt64, Nothing, Int, Vector{Int}, Bool, Bool,
                    ),
                )
            )
            @test !any(t -> t === Core.Box, ci_core_disk.first.slottypes)
            @test !any(s -> s isa Expr && any(a -> a === Core.Box, s.args), ci_core_disk.first.code)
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

    @testset "Disk-backed V_host, on_step callback, and resumable mid-Krylov checkpointing" begin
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

        E = MPSKit.effective_excitation_renormalization_energy(H_su2, qp_su2, envs_su2, envs_su2)
        H_eff = MPSKit.EffectiveExcitationHamiltonian(H_su2, envs_su2, envs_su2, E)
        op_cpu = MPSKitTaSK._ExcitationOp(H_eff, alg.alg_environments, MPSKitTaSK._effective_backend(alg.backend, qp_su2))
        op_dev = _MockDeviceOp(op_cpu, qp_su2)
        qp_dev = _to_mock_device(qp_su2)
        n0_d = MPSKitTaSK._qp_norm(qp_dev)
        phi_norm_d = rmul!(copy(qp_dev), inv(n0_d))
        n_sites = length(qp_dev.Xs)

        orths = (
            KrylovKit.ModifiedGramSchmidt2(),
            KrylovKit.ClassicalGramSchmidt2(),
            KrylovKit.ModifiedGramSchmidtIR(),
            KrylovKit.ClassicalGramSchmidtIR(),
            KrylovKit.ModifiedGramSchmidt(),
            KrylovKit.ClassicalGramSchmidt(),
        )

        @testset "Bit-exact disk_basis parity across all orthogonalizers & store_basis" begin
            for orth in orths
                alg_o = TaSK(; krylovdim = 12, tol = 1.0e-12, verbosity = 0, orth = orth)
                res_ram_st = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_o, alg_o.tol, b0_su2 * n0_d, ComplexF64(ev_su2), true
                )
                res_ram_ns = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_o, alg_o.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false
                )

                # Temp dir auto-cleanup when basis_dir === nothing
                seen_temp_dirs = String[]
                res_disk_st = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_o, alg_o.tol, b0_su2 * n0_d, ComplexF64(ev_su2), true;
                    disk_basis = true,
                    on_step = info -> push!(seen_temp_dirs, info.basis_dir),
                )
                _assert_bit_exact(res_disk_st, res_ram_st)
                @test length(res_disk_st.basis) == length(res_ram_st.basis)
                @test all(norm(a - b) == 0.0 for (a, b) in zip(res_disk_st.basis, res_ram_st.basis))
                @test !isempty(seen_temp_dirs) && !isdir(first(seen_temp_dirs))

                # Explicit basis_dir preserved on exit with v_0001.bin..
                mktempdir() do parent_dir
                    bdir = joinpath(parent_dir, "explicit_basis")
                    res_disk_ns = MPSKitTaSK._task_lanczos_offloaded(
                        op_dev, copy(phi_norm_d), alg_o, alg_o.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                        basis_dir = bdir,
                    )
                    _assert_bit_exact(res_disk_ns, res_ram_ns)
                    @test isempty(res_disk_ns.basis)
                    @test isdir(bdir)
                    @test isfile(joinpath(bdir, "v_0001.bin"))
                    if orth isa KrylovKit.Reorthogonalizer
                        for j in 1:length(res_disk_ns.energies)
                            @test isfile(joinpath(bdir, "v_$(lpad(j, 4, '0')).bin"))
                        end
                    end
                end
            end

            # Public task_lanczos & task_spectrum forwarding with disk_basis/basis_dir on CPU host QP
            alg_pub = TaSK(; krylovdim = 10, tol = 1.0e-12, verbosity = 0)
            res_pub_ref = task_lanczos(H_su2, qp_su2, alg_pub, envs_su2, envs_su2; b0 = b0_su2, expval = ev_su2, store_basis = true)
            mktempdir() do bdir
                res_pub_disk = task_lanczos(
                    H_su2, qp_su2, alg_pub, envs_su2, envs_su2;
                    b0 = b0_su2, expval = ev_su2, store_basis = true, offload_basis = true, basis_dir = bdir,
                )
                _assert_task_parity(res_pub_disk, res_pub_ref; atol = 1.0e-12)
                @test isfile(joinpath(bdir, "v_0001.bin"))
                @test isfile(joinpath(bdir, "v_$(lpad(length(res_pub_disk.energies), 4, '0')).bin"))
            end
            res_spec_ref = task_spectrum(H_su2, S_su2, gs_su2, k, alg_pub; envs = envs_su2)
            res_spec_disk = task_spectrum(H_su2, S_su2, gs_su2, k, alg_pub; envs = envs_su2, offload_basis = true, disk_basis = true)
            _assert_task_parity(res_spec_disk, res_spec_ref; atol = 1.0e-12)
        end

        @testset "O(1) host RAM & zero-alloc _read_basis_into! + 2-QP device alloc budget" begin
            alg_m = TaSK(; krylovdim = 10, tol = 1.0e-12, verbosity = 0)
            _reset_mock_counters!()
            res_disk = MPSKitTaSK._task_lanczos_offloaded(
                op_dev, copy(phi_norm_d), alg_m, alg_m.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                disk_basis = true,
            )
            k_steps = length(res_disk.energies)
            # Same 2-QP device allocation bound as in-RAM offload_basis (no extra GPU buffers!)
            @test _MOCK_DEV_ALLOCS[] <= (1 + k_steps + max(0, k_steps - 1)) * n_sites

            # Verify _read_basis_into! reuses a single pre-allocated host buffer without vector allocations
            mktempdir() do bdir
                lens = MPSKitTaSK._qp_site_lengths(qp_su2)
                store = MPSKitTaSK._DiskBasisStore{ComplexF64}(bdir, lens)
                buf = MPSKitTaSK._alloc_host_xs_buf(qp_su2)
                MPSKitTaSK._offload_xs_into_host!(buf, qp_su2)
                push!(store, buf)
                @test length(store) == 1
                read_buf = MPSKitTaSK._alloc_host_xs_buf(qp_su2)
                ptrs_before = [pointer(v) for v in read_buf]
                MPSKitTaSK._read_basis_into!(read_buf, store, 1)
                @test [pointer(v) for v in read_buf] == ptrs_before
                @test all(read_buf[i] == buf[i] for i in eachindex(buf))
            end
        end

        @testset "on_step callback contract (steps 1..m, unnormalized w_dev, manual save/load)" begin
            alg_cb = TaSK(; krylovdim = 8, tol = 1.0e-12, verbosity = 0)
            steps = Any[]
            mktempdir() do bdir
                res_cb = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_cb, alg_cb.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    basis_dir = bdir,
                    on_step = function (info)
                        w_norm = MPSKitTaSK._qp_norm(info.w_dev)
                        v_norm = MPSKitTaSK._qp_norm(info.v_dev)
                        push!(steps, (;
                            k = info.k,
                            krylovdim = info.krylovdim,
                            alpha = info.alpha,
                            beta = info.beta,
                            w1 = info.w1,
                            basis_dir = info.basis_dir,
                            v_file = info.v_file,
                            converged = info.converged,
                            w_norm = w_norm,
                            v_norm = v_norm,
                        ))
                    end,
                )
                m = length(res_cb.energies)
                @test length(steps) == m
                @test [s.k for s in steps] == collect(1:m)
                @test all(s.krylovdim == 8 for s in steps)
                @test all(abs(s.v_norm - 1.0) < 1.0e-12 for s in steps)
                @test all(abs(s.w_norm - s.beta) < 1.0e-12 for s in steps)
                @test all(s.basis_dir == bdir for s in steps)
                @test all(isfile(s.v_file) for s in steps)
                @test all(!s.converged for s in steps[1:(end - 1)])
                @test steps[end].converged
            end
        end

        @testset "Mid-Krylov interrupt (k=5) + resume (k=15) is bit-exact across orthogonalizers" begin
            for orth in (
                    KrylovKit.ModifiedGramSchmidt2(),
                    KrylovKit.ClassicalGramSchmidt2(),
                    KrylovKit.ModifiedGramSchmidtIR(),
                    KrylovKit.ModifiedGramSchmidt(),
                )
                alg_full = TaSK(; krylovdim = 15, tol = 1.0e-12, verbosity = 0, orth = orth)
                alg_part = TaSK(; krylovdim = 5, tol = 1.0e-12, verbosity = 0, orth = orth)

                res_full = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_full, alg_full.tol, b0_su2 * n0_d, ComplexF64(ev_su2), true;
                    disk_basis = true,
                )

                mktempdir() do ckpt_dir
                    ckpt_events_1 = Any[]
                    res_part = MPSKitTaSK._task_lanczos_offloaded(
                        op_dev, copy(phi_norm_d), alg_part, alg_part.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                        checkpoint_dir = ckpt_dir,
                        checkpoint_every = 3,
                        on_checkpoint = ev -> push!(ckpt_events_1, ev),
                    )
                    @test length(res_part.energies) == 5
                    # checkpoint_every = 3 saves at k=3 and at final step k=5
                    @test [e.k for e in ckpt_events_1] == [3, 5]
                    @test length(ckpt_events_1[1].new_v_files) == 3
                    @test basename.(ckpt_events_1[1].new_v_files) == ["v_0001.bin", "v_0002.bin", "v_0003.bin"]
                    @test basename.(ckpt_events_1[2].new_v_files) == ["v_0004.bin", "v_0005.bin"]
                    @test basename(ckpt_events_1[1].w_file) == "w_0003.bin"
                    @test basename(ckpt_events_1[2].w_file) == "w_0005.bin"
                    @test !isfile(joinpath(ckpt_dir, "w_0003.bin"))
                    @test isfile(joinpath(ckpt_dir, "w_0005.bin"))
                    @test isfile(joinpath(ckpt_dir, "lanczos_state.bin"))

                    # Drop corrupt/truncated stray .tmp files into ckpt_dir — resume must ignore them cleanly
                    write(joinpath(ckpt_dir, "v_0006.bin.tmp.99999"), UInt8[0x01, 0x02, 0x03])
                    write(joinpath(ckpt_dir, "lanczos_state.bin.tmp.99999"), UInt8[0x00])

                    # Count op calls during resume: must be exactly (15 - 5) == 10 (skips step 1..5!)
                    op_calls = Ref(0)
                    counting_op = function (x)
                        op_calls[] += 1
                        return op_dev(x)
                    end
                    ckpt_events_2 = Any[]
                    res_resumed = MPSKitTaSK._task_lanczos_offloaded(
                        counting_op, copy(phi_norm_d), alg_full, alg_full.tol, b0_su2 * n0_d, ComplexF64(ev_su2), true;
                        checkpoint_dir = ckpt_dir,
                        checkpoint_every = 3,
                        on_checkpoint = ev -> push!(ckpt_events_2, ev),
                    )
                    m_full = length(res_full.energies)
                    @test op_calls[] == m_full - 5
                    _assert_bit_exact(res_resumed, res_full)
                    @test length(res_resumed.basis) == length(res_full.basis)
                    @test all(norm(a - b) == 0.0 for (a, b) in zip(res_resumed.basis, res_full.basis))
                    expected_ckpts_2 = sort!(unique!([filter(j -> j % 3 == 0, 6:m_full); m_full]))
                    @test [e.k for e in ckpt_events_2] == expected_ckpts_2
                    @test basename.(ckpt_events_2[1].new_v_files) == ["v_0006.bin"]
                    if length(ckpt_events_2) >= 2 && ckpt_events_2[2].k == 9
                        @test basename.(ckpt_events_2[2].new_v_files) == ["v_0007.bin", "v_0008.bin", "v_0009.bin"]
                    end

                    # Resuming when k >= alg.krylovdim does 0 op(v) calls and returns bit-exact result!
                    op_calls[] = 0
                    res_already_done = MPSKitTaSK._task_lanczos_offloaded(
                        counting_op, copy(phi_norm_d), alg_full, alg_full.tol, b0_su2 * n0_d, ComplexF64(ev_su2), true;
                        checkpoint_dir = ckpt_dir,
                        checkpoint_every = 3,
                    )
                    @test op_calls[] == 0
                    _assert_bit_exact(res_already_done, res_full)
                end
            end

            # Resume via public task_lanczos on host QP (end-to-end)
            alg_pub_part = TaSK(; krylovdim = 5, tol = 1.0e-12, verbosity = 0)
            alg_pub_full = TaSK(; krylovdim = 12, tol = 1.0e-12, verbosity = 0)
            res_pub_full = task_lanczos(
                H_su2, qp_su2, alg_pub_full, envs_su2, envs_su2;
                b0 = b0_su2, expval = ev_su2, offload_basis = true, disk_basis = true,
            )
            mktempdir() do ckpt_dir
                task_lanczos(
                    H_su2, qp_su2, alg_pub_part, envs_su2, envs_su2;
                    b0 = b0_su2, expval = ev_su2, offload_basis = true,
                    checkpoint_dir = ckpt_dir, checkpoint_every = 2,
                )
                res_pub_resumed = task_lanczos(
                    H_su2, qp_su2, alg_pub_full, envs_su2, envs_su2;
                    b0 = b0_su2, expval = ev_su2, offload_basis = true,
                    checkpoint_dir = ckpt_dir, checkpoint_every = 2,
                )
                _assert_bit_exact(res_pub_resumed, res_pub_full)
            end
        end

        @testset "Manual save_lanczos_checkpoint / load_lanczos_checkpoint & fail-closed validation" begin
            alg_v = TaSK(; krylovdim = 6, tol = 1.0e-12, verbosity = 0)
            mktempdir() do ckpt_dir
                # Save via on_step + save_lanczos_checkpoint at step 4
                MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), TaSK(; krylovdim = 4, tol = 1.0e-12, verbosity = 0),
                    1.0e-12, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    basis_dir = ckpt_dir,
                    on_step = info -> info.k == 4 && save_lanczos_checkpoint(ckpt_dir, info),
                )
                ckpt = load_lanczos_checkpoint(ckpt_dir)
                @test ckpt.k == 4
                @test ckpt.eltype === ComplexF64
                @test ckpt.n_sites == n_sites

                # Resuming from manually saved checkpoint matches uninterrupted krylovdim = 6 bit-for-bit
                res_ref6 = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_v, alg_v.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    disk_basis = true,
                )
                res_man6 = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_v, alg_v.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir,
                )
                _assert_bit_exact(res_man6, res_ref6)

                # Fail closed on orthogonalizer mismatch
                alg_wrong_orth = TaSK(; krylovdim = 6, tol = 1.0e-12, verbosity = 0, orth = KrylovKit.ClassicalGramSchmidt2())
                @test_throws ArgumentError MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_wrong_orth, 1.0e-12, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir,
                )

                # Fail closed on b0 mismatch
                @test_throws ArgumentError MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_v, 1.0e-12, (b0_su2 * n0_d) + 1.0, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir,
                )

                # Fail closed on eltype mismatch (Float32 QP vs ComplexF64 checkpoint)
                H32 = heisenberg_XXX(ComplexF32, Trivial, FiniteChain(4); spin = 1 // 2)
                gs32 = FiniteMPS(rand, ComplexF32, 4, physicalspace(H32, 1), ℂ^2)
                normalize!(gs32)
                qp32, _, _ = project_tangent(S_z(ComplexF32, Trivial; spin = 1 // 2), 2, gs32)
                @test_throws ArgumentError MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, qp32, alg_v, 1.0e-12, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir,
                )

                # Fail closed on truncated/corrupt vector file
                open(joinpath(ckpt_dir, "v_0002.bin"), "w") do io
                    write(io, UInt8[0x4d, 0x4b, 0x54, 0x56, 0x01])
                end
                @test_throws ArgumentError load_lanczos_checkpoint(ckpt_dir)

                # Fail closed on corrupt state file
                open(joinpath(ckpt_dir, "lanczos_state.bin"), "w") do io
                    write(io, UInt8[0x00, 0x01, 0x02])
                end
                @test_throws ArgumentError load_lanczos_checkpoint(ckpt_dir)
            end

            # Resume after breakdown (β < tol_eff): 0 extra op(v) calls
            H4 = heisenberg_XXX(ComplexF64, Trivial, FiniteChain(4); spin = 1 // 2)
            gs4 = FiniteMPS(rand, ComplexF64, 4, physicalspace(H4, 1), ℂ^2)
            normalize!(gs4)
            envs4 = MPSKit.environments(gs4, H4, gs4)
            S4, = spin_probe(Trivial; spin = 1 // 2)
            qp4, b0_4, ev_4 = project_tangent(S4, 2, gs4)
            E4 = MPSKit.effective_excitation_renormalization_energy(H4, qp4, envs4, envs4)
            H_eff4 = MPSKit.EffectiveExcitationHamiltonian(H4, envs4, envs4, E4)
            alg_bd = TaSK(; krylovdim = 40, tol = 1.0e-12, verbosity = 0)
            op4 = MPSKitTaSK._ExcitationOp(H_eff4, alg_bd.alg_environments, MPSKitTaSK._effective_backend(alg_bd.backend, qp4))
            n0_4 = MPSKitTaSK._qp_norm(qp4)
            phi_norm4 = rmul!(copy(qp4), inv(n0_4))
            mktempdir() do ckpt_dir
                res_bd1 = MPSKitTaSK._task_lanczos_offloaded(
                    op4, copy(phi_norm4), alg_bd, alg_bd.tol, b0_4 * n0_4, ComplexF64(ev_4), true;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 5,
                )
                @test length(res_bd1.energies) < 40
                op_calls = Ref(0)
                res_bd2 = MPSKitTaSK._task_lanczos_offloaded(
                    x -> (op_calls[] += 1; op4(x)),
                    copy(phi_norm4), alg_bd, alg_bd.tol, b0_4 * n0_4, ComplexF64(ev_4), true;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 5,
                )
                @test op_calls[] == 0
                _assert_bit_exact(res_bd2, res_bd1)
            end
        end

        @testset "Goldfish hardening: crash atomicity, key/v1 guards, immutability, footguns, OOM bounds, promotion" begin
            alg_5 = TaSK(; krylovdim = 5, tol = 1.0e-12, verbosity = 0)
            alg_12 = TaSK(; krylovdim = 12, tol = 1.0e-12, verbosity = 0)
            res_ref_12 = MPSKitTaSK._task_lanczos_offloaded(
                op_dev, copy(phi_norm_d), alg_12, alg_12.tol, b0_su2 * n0_d, ComplexF64(ev_su2), true;
                disk_basis = true,
            )

            # 1. Preemption crash simulation: stale future w_0008.bin + v_0006.bin + v_0007.bin
            #    left behind without updating lanczos_state.bin (still committed at k=5).
            mktempdir() do ckpt_dir
                MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_5, alg_5.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 5,
                )
                @test isfile(joinpath(ckpt_dir, "w_0005.bin"))
                # Simulate mid-checkpoint crash at k=8 before lanczos_state.bin was renamed
                write(joinpath(ckpt_dir, "w_0008.bin"), UInt8[0xde, 0xad, 0xbe, 0xef])
                write(joinpath(ckpt_dir, "v_0006.bin"), UInt8[0x01, 0x02, 0x03])
                write(joinpath(ckpt_dir, "v_0007.bin"), UInt8[0x04, 0x05, 0x06])

                ckpt_loaded = load_lanczos_checkpoint(ckpt_dir)
                @test ckpt_loaded.k == 5
                @test basename(ckpt_loaded.w_file) == "w_0005.bin"

                res_crash_resume = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_12, alg_12.tol, b0_su2 * n0_d, ComplexF64(ev_su2), true;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 3,
                )
                _assert_bit_exact(res_crash_resume, res_ref_12)
                # Stale w_0005.bin and w_0008.bin pruned after next committed checkpoint
                w_files = filter(f -> startswith(f, "w_") && endswith(f, ".bin"), readdir(ckpt_dir))
                @test w_files == ["w_$(lpad(length(res_ref_12.energies), 4, '0')).bin"]
            end

            # 2. Fail-closed checkpoint_key mismatch AND v_0001.bin vs phi_norm mismatch
            mktempdir() do ckpt_dir
                MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_5, alg_5.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 5, checkpoint_key = UInt64(1),
                )
                # Mismatched checkpoint_key throws ArgumentError
                @test_throws ArgumentError MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_12, alg_12.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 5, checkpoint_key = UInt64(2),
                )
                # Matching checkpoint_key resumes cleanly
                res_key_ok = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_12, alg_12.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 5, checkpoint_key = UInt64(1),
                )
                _assert_bit_exact(res_key_ok, res_ref_12)
            end

            mktempdir() do ckpt_dir
                MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_5, alg_5.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 5,
                )
                # Different initial vector with identical (b0, expval, site_lengths, eltype, orth, key=0)
                phi_other = copy(phi_norm_d)
                rmul!(phi_other, -1.0)
                @test_throws ArgumentError MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, phi_other, alg_12, alg_12.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 5,
                )
            end

            # 3. Callback snapshot immutability (on_step & on_checkpoint)
            mktempdir() do ckpt_dir
                step_events = Any[]
                ckpt_events = Any[]
                res_imm = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), TaSK(; krylovdim = 7, tol = 1.0e-12, verbosity = 0),
                    1.0e-12, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 2,
                    on_step = e -> push!(step_events, e),
                    on_checkpoint = e -> push!(ckpt_events, e),
                )
                @test length(step_events) == length(res_imm.energies)
                @test all(length(e.alphas) == e.k && length(e.betas) == e.k for e in step_events)
                @test all(e.alphas[end] == e.alpha && e.betas[end] == e.beta for e in step_events)
                @test [e.k for e in ckpt_events] == [2, 4, 6, 7]
                @test all(length(e.alphas) == e.k && length(e.betas) == e.k for e in ckpt_events)
                @test all(e.betas[end] == e.beta for e in ckpt_events)
            end

            # 4. Footgun guards: disk_basis/basis_dir require offload_basis=true;
            #    checkpoint_dir without checkpoint_every defaults to 1 and auto-resumes.
            alg_fg = TaSK(; krylovdim = 4, tol = 1.0e-12, verbosity = 0)
            @test_throws ArgumentError task_lanczos(
                H_su2, qp_su2, alg_fg, envs_su2, envs_su2;
                b0 = b0_su2, expval = ev_su2, offload_basis = false, disk_basis = true,
            )
            mktempdir() do d
                @test_throws ArgumentError task_lanczos(
                    H_su2, qp_su2, alg_fg, envs_su2, envs_su2;
                    b0 = b0_su2, expval = ev_su2, offload_basis = false, basis_dir = d,
                )
                @test_throws ArgumentError task_spectrum(
                    H_su2, S_su2, gs_su2, k, alg_fg;
                    envs = envs_su2, offload_basis = false, disk_basis = true,
                )
                @test_throws ArgumentError task_spectrum(
                    H_su2, S_su2, gs_su2, k, alg_fg;
                    envs = envs_su2, offload_basis = false, basis_dir = d,
                )
            end
            mktempdir() do ckpt_dir
                ev_default = Any[]
                task_lanczos(
                    H_su2, qp_su2, alg_fg, envs_su2, envs_su2;
                    b0 = b0_su2, expval = ev_su2, offload_basis = true,
                    checkpoint_dir = ckpt_dir,
                    on_checkpoint = e -> push!(ev_default, e),
                )
                @test [e.k for e in ev_default] == [1, 2, 3, 4]
                @test isfile(joinpath(ckpt_dir, "lanczos_state.bin"))
                @test isfile(joinpath(ckpt_dir, "w_0004.bin"))
                # Resume to krylovdim=8 without passing checkpoint_every -> defaults to 1 and matches
                alg_fg8 = TaSK(; krylovdim = 8, tol = 1.0e-12, verbosity = 0)
                res_fg8_ref = task_lanczos(
                    H_su2, qp_su2, alg_fg8, envs_su2, envs_su2;
                    b0 = b0_su2, expval = ev_su2, offload_basis = true, disk_basis = true,
                )
                res_fg8 = task_lanczos(
                    H_su2, qp_su2, alg_fg8, envs_su2, envs_su2;
                    b0 = b0_su2, expval = ev_su2, offload_basis = true,
                    checkpoint_dir = ckpt_dir,
                )
                _assert_bit_exact(res_fg8, res_fg8_ref)
            end

            # 5. Truncated resume (ckpt.k = 6, resume with krylovdim = 1, store_basis = false):
            #    returned phi0 must match V[1] (NOT V[6]).
            mktempdir() do ckpt_dir
                alg_6 = TaSK(; krylovdim = 6, tol = 1.0e-12, verbosity = 0)
                alg_1 = TaSK(; krylovdim = 1, tol = 1.0e-12, verbosity = 0)
                MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_6, alg_6.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 6,
                )
                res_trunc = MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_1, alg_1.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    checkpoint_dir = ckpt_dir,
                )
                @test length(res_trunc.energies) == 1
                @test norm(res_trunc.phi0 - phi_norm_d) < 1.0e-12
            end

            # 6. Corrupt binary headers with huge n_sites or huge k throw ArgumentError (NOT OutOfMemoryError)
            mktempdir() do bad_dir
                huge_n = Int64(typemax(Int64) ÷ 16)
                # Huge n_sites in lanczos_state.bin
                open(joinpath(bad_dir, "lanczos_state.bin"), "w") do io
                    write(io, MPSKitTaSK._STATE_MAGIC...)
                    write(io, MPSKitTaSK._CKPT_FORMAT_VERSION)
                    write(io, MPSKitTaSK._CKPT_ENDIAN_MARKER)
                    write(io, MPSKitTaSK._eltype_tag(ComplexF64))
                    write(io, UInt8(0))
                    write(io, UInt8(2))
                    write(io, Float64(0.0))
                    write(io, UInt64(0))
                    write(io, huge_n)
                end
                @test_throws ArgumentError load_lanczos_checkpoint(bad_dir)

                # Huge k in lanczos_state.bin
                open(joinpath(bad_dir, "lanczos_state.bin"), "w") do io
                    write(io, MPSKitTaSK._STATE_MAGIC...)
                    write(io, MPSKitTaSK._CKPT_FORMAT_VERSION)
                    write(io, MPSKitTaSK._CKPT_ENDIAN_MARKER)
                    write(io, MPSKitTaSK._eltype_tag(ComplexF64))
                    write(io, UInt8(0))
                    write(io, UInt8(2))
                    write(io, Float64(0.0))
                    write(io, UInt64(0))
                    write(io, Int64(1))
                    write(io, Int64(4))
                    write(io, huge_n)
                end
                @test_throws ArgumentError load_lanczos_checkpoint(bad_dir)

                # Huge n_sites in a vector file
                bad_vec = joinpath(bad_dir, "v_0001.bin")
                open(bad_vec, "w") do io
                    write(io, MPSKitTaSK._VEC_MAGIC...)
                    write(io, MPSKitTaSK._CKPT_FORMAT_VERSION)
                    write(io, MPSKitTaSK._CKPT_ENDIAN_MARKER)
                    write(io, MPSKitTaSK._eltype_tag(ComplexF64))
                    write(io, Int64(1))
                    write(io, huge_n)
                end
                dummy_buf = [Vector{ComplexF64}(undef, 4)]
                @test_throws ArgumentError MPSKitTaSK._read_vec_file_into!(dummy_buf, bad_vec, 1)
            end

            # 7a. Real -> complex promoted resume test (CPU: Float64 phi0 promoted to ComplexF64 by op)
            rng_p = MersenneTwister(123)
            H_real = heisenberg_XXX(Float64, Trivial, FiniteChain(4); spin = 1 // 2)
            gs_real = FiniteMPS((T, V) -> randn(rng_p, T, V), Float64, 4, physicalspace(H_real, 1), ℂ^2)
            normalize!(gs_real)
            H_cplx = complex(H_real)
            qp_real, b0_r, ev_r = project_tangent(S_z(Float64, Trivial; spin = 1 // 2), 2, gs_real)
            @test scalartype(qp_real) === Float64
            qp_cplx_tpl = MPSKitTaSK._promote_qp_to_complex(qp_real, ComplexF64)
            gs_cplx = qp_cplx_tpl.left_gs
            envs_rc = MPSKit.environments(gs_cplx, H_cplx, gs_cplx)
            E_rc = MPSKit.effective_excitation_renormalization_energy(H_cplx, qp_cplx_tpl, envs_rc, envs_rc)
            H_eff_rc = MPSKit.EffectiveExcitationHamiltonian(H_cplx, envs_rc, envs_rc, E_rc)
            alg_p4 = TaSK(; krylovdim = 4, tol = 1.0e-12, verbosity = 0)
            alg_p8 = TaSK(; krylovdim = 8, tol = 1.0e-12, verbosity = 0)
            op_rc = MPSKitTaSK._ExcitationOp(H_eff_rc, alg_p8.alg_environments, MPSKitTaSK._effective_backend(alg_p8.backend, gs_cplx))
            op_prom_ckpt = function (x::MPSKit.QP)
                if scalartype(x) <: Real
                    xc = MPSKit.LeftGaugedQP(
                        qp_cplx_tpl.left_gs, qp_cplx_tpl.right_gs, qp_cplx_tpl.VLs,
                        [TensorMap{ComplexF64}(ComplexF64.(t.data), space(t)) for t in x.Xs], x.momentum,
                    )
                    return op_rc(xc)
                end
                return op_rc(x)
            end
            n0_r = MPSKitTaSK._qp_norm(qp_real)
            phi_norm_r = rmul!(copy(qp_real), inv(n0_r))
            res_p_ref = MPSKitTaSK._task_lanczos_offloaded(
                op_prom_ckpt, copy(phi_norm_r), alg_p8, alg_p8.tol, b0_r * n0_r, ComplexF64(ev_r), true;
                disk_basis = true,
            )
            mktempdir() do ckpt_dir
                MPSKitTaSK._task_lanczos_offloaded(
                    op_prom_ckpt, copy(phi_norm_r), alg_p4, alg_p4.tol, b0_r * n0_r, ComplexF64(ev_r), false;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 2,
                )
                ckpt_p = load_lanczos_checkpoint(ckpt_dir)
                @test ckpt_p.v_promoted
                @test ckpt_p.eltype === ComplexF64
                res_p_resumed = MPSKitTaSK._task_lanczos_offloaded(
                    op_prom_ckpt, copy(phi_norm_r), alg_p8, alg_p8.tol, b0_r * n0_r, ComplexF64(ev_r), true;
                    checkpoint_dir = ckpt_dir, checkpoint_every = 2,
                )
                _assert_bit_exact(res_p_resumed, res_p_ref)
                @test scalartype(res_p_resumed.phi0) === ComplexF64
                @test length(res_p_resumed.basis) == length(res_p_ref.basis)
                @test all(norm(a - b) == 0.0 for (a, b) in zip(res_p_resumed.basis, res_p_ref.basis))
            end

            # 7b. on_step.v_file === nothing when !keep_all_host (MGS + store_basis=false + basis_dir)
            mktempdir() do bdir
                alg_mgs = TaSK(; krylovdim = 5, tol = 1.0e-12, verbosity = 0, orth = KrylovKit.ModifiedGramSchmidt())
                v_files_seen = Any[]
                MPSKitTaSK._task_lanczos_offloaded(
                    op_dev, copy(phi_norm_d), alg_mgs, alg_mgs.tol, b0_su2 * n0_d, ComplexF64(ev_su2), false;
                    basis_dir = bdir,
                    on_step = e -> push!(v_files_seen, e.v_file),
                )
                @test length(v_files_seen) == 5
                @test all(isnothing, v_files_seen)
            end
        end

        @testset "POSIX / tmpfs / gcsfuse mount guards & _make_basis_tempdir" begin
            mktempdir() do root
                # Synthetic /proc/mounts covering root, spaces/tabs/backslashes, tmpfs, ramfs, and gcsfuse variants.
                mounts_file = joinpath(root, "proc_mounts")
                existing_posix = joinpath(root, "local_disk")
                existing_tmpfs = joinpath(root, "ram_tmp")
                existing_ramfs = joinpath(root, "ram_fs")
                existing_gcs1 = joinpath(root, "gcs_mount")
                existing_gcs2 = joinpath(root, "my gcs\\dir")
                existing_gcs3 = joinpath(root, "src_gcs")
                for d in (existing_posix, existing_tmpfs, existing_ramfs, existing_gcs1, existing_gcs2, existing_gcs3)
                    mkpath(d)
                end
                enc = s -> replace(replace(replace(replace(s, "\\" => "\\134"), " " => "\\040"), "\t" => "\\011"), "\n" => "\\012")
                mounts_lines = [
                    "# comment line",
                    "malformed",
                    "/dev/sda1 / ext4 rw 0 0",
                    "/dev/nvme0n1 $(enc(realpath(existing_posix))) ext4 rw 0 0",
                    "tmpfs $(enc(realpath(existing_tmpfs))) tmpfs rw 0 0",
                    "ramfs $(enc(realpath(existing_ramfs))) ramfs rw 0 0",
                    "bucket-name $(enc(realpath(existing_gcs1))) fuse.gcsfuse rw 0 0",
                    "bucket-2 $(enc(realpath(existing_gcs2))) fuse.mygcsfuse rw 0 0",
                    "gcsfuse-src $(enc(realpath(existing_gcs3))) fuse rw 0 0",
                ]
                write(mounts_file, join(mounts_lines, "\n") * "\n")

                parsed = MPSKitTaSK._parse_proc_mounts(mounts_lines)
                @test length(parsed) == 7
                @test parsed[6][1] == realpath(existing_gcs2)
                @test MPSKitTaSK._unescape_mount_field("a\\040b\\011c\\012d\\134e") == "a b\tc\nd\\e"

                # Longest-prefix match and deepest-existing-ancestor walk for nonexistent nested paths.
                nested_posix = joinpath(existing_posix, "does", "not", "exist")
                nested_tmpfs = joinpath(existing_tmpfs, "sub", "dir")
                nested_ramfs = joinpath(existing_ramfs, "sub")
                nested_gcs1 = joinpath(existing_gcs1, "bucket", "ckpt")
                nested_gcs2 = joinpath(existing_gcs2, "nested")
                nested_gcs3 = joinpath(existing_gcs3, "nested")

                @test MPSKitTaSK._mount_info(nested_posix; mounts_path = mounts_file) == ("/dev/nvme0n1", "ext4")
                @test !MPSKitTaSK._is_tmpfs(nested_posix; mounts_path = mounts_file)
                @test !MPSKitTaSK._is_gcsfuse(nested_posix; mounts_path = mounts_file)

                @test MPSKitTaSK._is_tmpfs(nested_tmpfs; mounts_path = mounts_file)
                @test !MPSKitTaSK._is_gcsfuse(nested_tmpfs; mounts_path = mounts_file)
                @test MPSKitTaSK._is_tmpfs(nested_ramfs; mounts_path = mounts_file)

                @test MPSKitTaSK._is_gcsfuse(nested_gcs1; mounts_path = mounts_file)
                @test MPSKitTaSK._is_gcsfuse(nested_gcs2; mounts_path = mounts_file)
                @test MPSKitTaSK._is_gcsfuse(nested_gcs3; mounts_path = mounts_file)
                @test !MPSKitTaSK._is_tmpfs(nested_gcs1; mounts_path = mounts_file)

                # Missing mounts file fails safely (macOS/Windows behavior).
                @test MPSKitTaSK._mount_info(nested_posix; mounts_path = joinpath(root, "nonexistent_mounts")) == ("", "")

                # _check_local_posix_dir rejects gcsfuse, warns on tmpfs/ramfs, passes silently on POSIX.
                @test MPSKitTaSK._check_local_posix_dir(nested_posix, "basis_dir"; mounts_path = mounts_file) === nothing
                @test_throws ArgumentError MPSKitTaSK._check_local_posix_dir(nested_gcs1, "checkpoint_dir"; mounts_path = mounts_file)
                @test_throws ArgumentError MPSKitTaSK._check_local_posix_dir(nested_gcs2, "basis_dir"; mounts_path = mounts_file)
                @test_throws ArgumentError MPSKitTaSK._check_local_posix_dir(nested_gcs3, "basis_dir"; mounts_path = mounts_file)
                @test_logs (:warn, r"tmpfs/ramfs") MPSKitTaSK._check_local_posix_dir(nested_tmpfs, "basis_dir"; mounts_path = mounts_file)
                @test_logs MPSKitTaSK._check_local_posix_dir(nested_tmpfs, "basis_dir"; warn_tmpfs = false, mounts_path = mounts_file)

                # _make_basis_tempdir ENV precedence: MPSKIT_BASIS_DIR > MPSKITDISK_TMPDIR > MPSKIT_ENV_DIR.
                d_basis = joinpath(root, "env_basis")
                d_disk = joinpath(root, "env_disk")
                d_env = joinpath(root, "env_env")
                d_scratch = joinpath(root, "env_scratch")
                mkpath(d_scratch)
                saved = Dict(k => get(ENV, k, nothing) for k in ("MPSKIT_BASIS_DIR", "MPSKITDISK_TMPDIR", "MPSKIT_ENV_DIR", "SCRATCH", "TMPDIR"))
                try
                    for k in keys(saved)
                        delete!(ENV, k)
                    end
                    ENV["MPSKIT_ENV_DIR"] = d_env
                    p1 = MPSKitTaSK._make_basis_tempdir(; mounts_path = mounts_file)
                    @test startswith(p1, d_env) && isdir(p1)
                    rm(p1; recursive = true, force = true)

                    ENV["MPSKITDISK_TMPDIR"] = d_disk
                    p2 = MPSKitTaSK._make_basis_tempdir(; mounts_path = mounts_file)
                    @test startswith(p2, d_disk) && isdir(p2)
                    rm(p2; recursive = true, force = true)

                    ENV["MPSKIT_BASIS_DIR"] = d_basis
                    p3 = MPSKitTaSK._make_basis_tempdir(; mounts_path = mounts_file)
                    @test startswith(p3, d_basis) && isdir(p3)
                    rm(p3; recursive = true, force = true)

                    # Reject gcsfuse explicit ENV dir.
                    ENV["MPSKIT_BASIS_DIR"] = nested_gcs1
                    @test_throws ArgumentError MPSKitTaSK._make_basis_tempdir(; mounts_path = mounts_file)

                    # Fallback to SCRATCH when default tempdir has insufficient space.
                    delete!(ENV, "MPSKIT_BASIS_DIR")
                    delete!(ENV, "MPSKITDISK_TMPDIR")
                    delete!(ENV, "MPSKIT_ENV_DIR")
                    ENV["SCRATCH"] = d_scratch
                    ENV["TMPDIR"] = existing_tmpfs
                    p4 = MPSKitTaSK._make_basis_tempdir(; min_free_bytes = Int64(0), mounts_path = mounts_file)
                    @test startswith(p4, joinpath(d_scratch, "tmp_mpskittask_basis")) && isdir(p4)
                    rm(p4; recursive = true, force = true)

                    # When SCRATCH is unavailable, fall back to tempdir() (warning if tmpfs).
                    delete!(ENV, "SCRATCH")
                    ENV["TMPDIR"] = existing_tmpfs
                    p5 = @test_logs (:warn, r"tmpfs/ramfs") MPSKitTaSK._make_basis_tempdir(; min_free_bytes = Int64(0), mounts_path = mounts_file)
                    @test startswith(p5, existing_tmpfs) && isdir(p5)
                    rm(p5; recursive = true, force = true)

                    # Regression (c): nonexistent TMPDIR under gcsfuse falls back to SCRATCH without creating gcsfuse dir.
                    ENV["SCRATCH"] = d_scratch
                    ENV["TMPDIR"] = nested_gcs1
                    @test !ispath(nested_gcs1)
                    p6 = MPSKitTaSK._make_basis_tempdir(; min_free_bytes = Int64(0), mounts_path = mounts_file)
                    @test startswith(p6, joinpath(d_scratch, "tmp_mpskittask_basis")) && isdir(p6)
                    @test !ispath(nested_gcs1)
                    rm(p6; recursive = true, force = true)
                finally
                    for (k, v) in saved
                        if v === nothing
                            delete!(ENV, k)
                        else
                            ENV[k] = v
                        end
                    end
                end

                # Regression (a): duplicate mountpoint over-mount uses last-match-wins (autofs shadowed by fuse.gcsfuse).
                overmount_dir = joinpath(root, "auto_gcs")
                mkpath(overmount_dir)
                overmount_file = joinpath(root, "proc_mounts_overmount")
                write(
                    overmount_file,
                    join(
                        [
                            "/dev/sda1 / ext4 rw 0 0",
                            "systemd-1 $(enc(realpath(overmount_dir))) autofs rw 0 0",
                            "my-bucket $(enc(realpath(overmount_dir))) fuse.gcsfuse rw 0 0",
                        ],
                        "\n",
                    ) * "\n",
                )
                @test MPSKitTaSK._mount_info(joinpath(overmount_dir, "ckpt"); mounts_path = overmount_file) == ("my-bucket", "fuse.gcsfuse")
                @test MPSKitTaSK._is_gcsfuse(joinpath(overmount_dir, "ckpt"); mounts_path = overmount_file)

                # Regression (b): prefix-boundary check (`/tmp` mount must NOT match `/tmp2/foo`).
                prefix_dir = joinpath(root, "tmp")
                prefix_sib = joinpath(root, "tmp2")
                mkpath(prefix_dir)
                mkpath(prefix_sib)
                prefix_file = joinpath(root, "proc_mounts_prefix")
                write(
                    prefix_file,
                    join(
                        [
                            "/dev/sda1 / ext4 rw 0 0",
                            "tmpfs $(enc(realpath(prefix_dir))) tmpfs rw 0 0",
                        ],
                        "\n",
                    ) * "\n",
                )
                @test MPSKitTaSK._is_tmpfs(joinpath(prefix_dir, "foo"); mounts_path = prefix_file)
                @test !MPSKitTaSK._is_tmpfs(joinpath(prefix_sib, "foo"); mounts_path = prefix_file)
                @test MPSKitTaSK._mount_info(joinpath(prefix_sib, "foo"); mounts_path = prefix_file) == ("/dev/sda1", "ext4")
            end
        end

        @testset "task_lanczos gs_energy & qp_storage passthrough" begin
            alg_gs = TaSK(; krylovdim = 8, tol = 1.0e-12, verbosity = 0)
            n0_q = MPSKitTaSK._qp_norm(qp_su2)
            phi_q = rmul!(copy(qp_su2), inv(n0_q))
            E_ref = MPSKit.effective_excitation_renormalization_energy(H_su2, phi_q, envs_su2, envs_su2)
            res_ref = task_lanczos(H_su2, qp_su2, alg_gs, envs_su2, envs_su2; b0 = b0_su2, expval = ev_su2)
            res_e = task_lanczos(H_su2, qp_su2, alg_gs, envs_su2, envs_su2; b0 = b0_su2, expval = ev_su2, gs_energy = E_ref)
            _assert_bit_exact(res_e, res_ref)

            # Passing a shifted gs_energy confirms the override is actually used (shifts energies linearly).
            E_shifted = E_ref .- 0.25
            res_shift = task_lanczos(H_su2, qp_su2, alg_gs, envs_su2, envs_su2; b0 = b0_su2, expval = ev_su2, gs_energy = E_shifted)
            @test !(res_shift.energies ≈ res_ref.energies)

            if MPSKitTaSK._supports_excitation_storage()
                st = MPSKit.environment_storage((envs_su2, envs_su2))
                res_st = task_lanczos(H_su2, qp_su2, alg_gs, envs_su2, envs_su2; b0 = b0_su2, expval = ev_su2, qp_storage = st)
                _assert_bit_exact(res_st, res_ref)
            else
                res_st = @test_logs (:warn, r"does not support `storage`") task_lanczos(
                    H_su2, qp_su2, alg_gs, envs_su2, envs_su2;
                    b0 = b0_su2, expval = ev_su2, qp_storage = :ignored,
                )
                _assert_bit_exact(res_st, res_ref)
            end
        end
    end
end
