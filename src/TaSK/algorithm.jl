"""
    TaSK(; krylovdim = 30, tol = MPSKit.Defaults.tol, verbosity = MPSKit.Defaults.verbosity, orth = KrylovKit.ModifiedGramSchmidt2(), kwargs...)

Tangent-space Krylov (TaSK) algorithm: a Lanczos recursion of the excitation Hamiltonian
within the quasiparticle tangent space of a ground state (arXiv:2510.07279).

`verbosity` follows the MPSKit levels (`0`: none, `1`: warnings, `2`: start/finish,
`3`: every Lanczos step), reporting the lowest Ritz value (`obj`, the lowest excitation energy resolved so far)
and its residual norm (`err`).
"""
@kwdef struct TaSK{O, E, B, F} <: MPSKit.Algorithm
    krylovdim::Int = 30
    tol::Float64 = MPSKit.Defaults.tol
    verbosity::Int = MPSKit.Defaults.verbosity
    orth::O = KrylovKit.ModifiedGramSchmidt2()
    alg_environments::E = MPSKit.Defaults.alg_environments(; dynamic_tols = false)
    backend::B = MPSKit.Defaults.backend()
    finalize::F = MPSKit.Defaults._finalize
end

"""
    TaSKResult

Result of a TaSK Lanczos run: poles `energies` with spectral `weights` (summing to `b0^2`),
the Krylov tridiagonal matrix `T_kr`, the norm `b0` of the projected initial state,
the ground-state expectation value `expval`, the initial vector `phi0` and the Krylov `basis`.
"""
struct TaSKResult{T <: Real, C <: Number, Q, M <: SymTridiagonal{T}}
    energies::Vector{T}
    weights::Vector{T}
    T_kr::M
    b0::T
    expval::C
    phi0::Q
    basis::Vector{Q}
end

"""
    task_lanczos(H, phi0::MPSKit.QP, alg::TaSK = TaSK(), lenvs = nothing, renvs = nothing; kwargs...) -> TaSKResult

Run the TaSK Lanczos recursion of the effective excitation Hamiltonian of `H` starting from the
tangent vector `phi0`.

When `offload_basis = true` and `phi0` resides on a non-host device (e.g. a GPU), Krylov basis
vectors are stored in host RAM and staged onto the device one at a time via a single reusable
staging buffer during reorthogonalization; all prior basis vectors and staging buffers are freed
from the device before each `H_eff(v)` application so only `v` and the output `w = H_eff(v)`
occupy device memory during the excitation sweep (at most 2 quasiparticle vectors during `op(v)`,
and at most 3 during reorthogonalization). Set `reuse_phi0 = true` when the caller does not need
`phi0` preserved after the call (as done automatically by [`task_spectrum`](@ref)) to avoid
allocating a separate normalized copy of `phi0` on the device. If `store_basis = true`, the
returned `basis` and `phi0` are coherent host-backed `QP` states sharing a single host-adapted
ground-state/nullspace template so the full basis remains in host RAM; if `store_basis = false`,
`basis` is empty and `phi0` remains device-backed. When `phi0` already resides in host memory,
`offload_basis = true` delegates directly to the standard `KrylovKit.LanczosIterator` path without
extra copies.
"""
function task_lanczos(
        H, phi0::MPSKit.QP, alg::TaSK = TaSK(),
        lenvs = nothing,
        renvs = nothing;
        gs_envs = nothing,
        envs = gs_envs,
        b0::Real = 1.0,
        expval::Number = 0.0,
        store_basis::Bool = true,
        offload_basis::Bool = false,
        reuse_phi0::Bool = false
    )
    if isnothing(lenvs) && !isnothing(envs)
        lenvs = envs
    end
    H, phi0, lenvs, renvs = _gpu_uniform_complex(H, phi0, lenvs, renvs)
    if isnothing(lenvs)
        lenvs = MPSKit.environments(phi0.left_gs, H, phi0.left_gs)
    end
    if isnothing(renvs)
        renvs = !MPSKit.istopological(phi0) ? lenvs : MPSKit.environments(phi0.right_gs, H, phi0.right_gs)
    end
    TR = real(scalartype(phi0))
    TC = complex(scalartype(phi0))
    n0 = _qp_norm(phi0)
    if n0 < alg.tol
        if offload_basis && store_basis && !_is_host_qp(phi0)
            host_tpl = _to_host_template(phi0)
            phi0_host = _wrap_host_qp(host_tpl, _offload_xs_to_host(phi0))
            return TaSKResult(TR[], TR[], SymTridiagonal(TR[], TR[]), TR(b0 * n0), TC(expval), phi0_host, [phi0_host])
        end
        return TaSKResult(TR[], TR[], SymTridiagonal(TR[], TR[]), TR(b0 * n0), TC(expval), phi0, store_basis ? [phi0] : typeof(phi0)[])
    end

    phi_norm = reuse_phi0 ? phi0 : copy(phi0)
    rmul!(phi_norm, inv(TR(n0)))
    total_b0 = TR(b0 * n0)

    E = MPSKit.effective_excitation_renormalization_energy(H, phi_norm, lenvs, renvs)
    H_eff = MPSKit.EffectiveExcitationHamiltonian(H, lenvs, renvs, E)
    backend_eff = _effective_backend(alg.backend, phi_norm)
    op = _ExcitationOp(H_eff, alg.alg_environments, backend_eff)
    tol_eff = TR === Float64 ? alg.tol : max(alg.tol, Float64(eps(TR)^(3 / 4)))

    if offload_basis && !_is_host_qp(phi_norm)
        return try
            _task_lanczos_offloaded(
                op, phi_norm, alg, tol_eff, total_b0, TC(expval), store_basis
            )
        finally
            _release_excitation_op!(H_eff)
        end
    end

    iter = KrylovKit.LanczosIterator(op, phi_norm, alg.orth)
    log = IterLog("TaSK")
    fact = try
        with_verbosity(; alg.verbosity) do
            fact = KrylovKit.initialize(iter)
            @log_initialization loginit!(log, _lowest_ritz(fact)...)
            while length(fact) < alg.krylovdim && KrylovKit.normres(fact) >= tol_eff
                fact = KrylovKit.expand!(iter, fact)
                @log_iteration logiter!(log, length(fact), _lowest_ritz(fact)...)
            end
            @log_convergence logfinish!(log, length(fact), _lowest_ritz(fact)...)
            return fact
        end
    finally
        _release_excitation_op!(H_eff)
    end

    αs = copy(fact.αs)
    βs = copy(fact.βs)
    if length(βs) == length(αs)
        pop!(βs)
    end

    T_kr = SymTridiagonal(αs, βs)
    F = eigen(T_kr)
    energies = F.values
    weights = (total_b0^2) .* abs2.(F.vectors[1, :])

    basis = store_basis ? [fact.V[i] for i in 1:length(fact)] : typeof(phi0)[]
    return TaSKResult(energies, weights, T_kr, total_b0, TC(expval), fact.V[1], basis)
end

# Scale-invariant Hermiticity check relative to `‖A v‖ = hypot(α, β₁, β₂)` (mirrors KrylovKit's
# `warn_nonhermitian` scaling so large/small operator scales are never falsely rejected).
@inline function _check_hermitian(α, β₁, β₂)
    n = hypot(α, β₁, β₂)
    iszero(n) && return nothing
    tol = eps(one(n))^(2 / 5)
    abs(imag(α)) <= tol * n ||
        error("operator does not appear to be hermitian: $(imag(α)) vs $n")
    return nothing
end

# Residual norm `βₖ |uₖ|` and value of the lowest Ritz pair of the Lanczos factorization,
# as reported by the iteration log
function _lowest_ritz(fact)
    F = eigen(KrylovKit.rayleighquotient(fact), 1:1)
    return Float64(KrylovKit.normres(fact) * abs(F.vectors[end, 1])), only(F.values)
end

function _lowest_ritz_tridiag(αs::AbstractVector, βs::AbstractVector)
    k = length(αs)
    F = eigen(SymTridiagonal(αs, βs[1:(k - 1)]), 1:1)
    return Float64(βs[k] * abs(F.vectors[end, 1])), only(F.values)
end

struct _CGSStyle end
struct _MGSStyle end

@inline _orth_style(::Union{KrylovKit.ClassicalGramSchmidt, KrylovKit.ClassicalGramSchmidt2, KrylovKit.ClassicalGramSchmidtIR}) = _CGSStyle()
@inline _orth_style(::Union{KrylovKit.ModifiedGramSchmidt, KrylovKit.ModifiedGramSchmidt2, KrylovKit.ModifiedGramSchmidtIR}) = _MGSStyle()
@inline _orth_style(orth) = throw(ArgumentError("offload_basis = true does not support orthogonalizer of type $(typeof(orth))"))

# Three-term Lanczos recurrence (classical vs modified inner-product order).
# `v_prev` is staged from `V_host[k-1]` into `q_dev` when `V_host` stores all vectors (so `v_prev`
# need not stay resident on the device during `op(v)`).
function _lanczos_three_term!(::_CGSStyle, w, v_prev, v, βold)
    α = inner(v, w)
    w = add!!(w, v_prev, -convert(scalartype(v), βold))
    w = add!!(w, v, -α)
    return w, α
end
function _lanczos_three_term!(::_MGSStyle, w, v_prev, v, βold)
    w = add!!(w, v_prev, -convert(scalartype(v), βold))
    α = inner(v, w)
    w = add!!(w, v, -α)
    return w, α
end

# Full MGS/CGS pass against `V[1..k]` using a single reusable device staging buffer `q_dev`
# for `V_host[1..k-1]` and the already-resident device vector `v = V[k]`.
# Note: when `q_dev` already holds `V_host[k-1]` from `_lanczos_three_term!`, for `k == 2` we
# reuse `q_dev` directly without re-staging; for `k >= 3` we stage `V_host[1..k-1]` in order.
function _reorth_pass!(::_MGSStyle, w, V_host, q_dev, v, k::Int, s_buf)
    if k == 2
        sp = inner(q_dev, w)
        w = add!!(w, q_dev, -sp)
    else
        @inbounds for j in 1:(k - 1)
            _stage_host_to_qp!(q_dev, V_host[j])
            s = inner(q_dev, w)
            w = add!!(w, q_dev, -s)
        end
    end
    sv = inner(v, w)
    w = add!!(w, v, -sv)
    return w, sv
end

function _reorth_pass!(::_CGSStyle, w, V_host, q_dev, v, k::Int, s_buf::Vector)
    resize!(s_buf, k)
    if k == 2
        @inbounds s_buf[1] = inner(q_dev, w)
        @inbounds s_buf[2] = inner(v, w)
        @inbounds w = add!!(w, q_dev, -s_buf[1])
        @inbounds w = add!!(w, v, -s_buf[2])
        return w, @inbounds(s_buf[2])
    end
    @inbounds for j in 1:(k - 1)
        _stage_host_to_qp!(q_dev, V_host[j])
        s_buf[j] = inner(q_dev, w)
    end
    @inbounds s_buf[k] = inner(v, w)
    @inbounds for j in 1:(k - 1)
        _stage_host_to_qp!(q_dev, V_host[j])
        w = add!!(w, q_dev, -s_buf[j])
    end
    @inbounds w = add!!(w, v, -s_buf[k])
    return w, @inbounds(s_buf[k])
end

@inline function _reorth_one!(::Val{:init}, style, w, V_host, q_dev, v, k::Int, s_buf)
    dα = inner(v, w)
    return add!!(w, v, -dα), dα
end
@inline function _reorth_one!(::Val{:expand}, style, w, V_host, q_dev, v, k::Int, s_buf)
    return _reorth_pass!(style, w, V_host, q_dev, v, k, s_buf)
end

# Shared reorthogonalization + final residual-norm driver for step 1 (`Val(:init)`) and step
# `k >= 2` (`Val(:expand)`). Evaluates `_qp_norm(w)` only where required: once after projection
# for single-pass CGS/MGS, once after the mandatory second pass for CGS2/MGS2 (never pre-pass),
# and pre/post as needed by the iterative reorthogonalization criterion for CGSIR/MGSIR.
function _reorthogonalize_offloaded!(
        mode, style, ::Union{KrylovKit.ClassicalGramSchmidt, KrylovKit.ModifiedGramSchmidt},
        w, α, βold_ref, V_host, q_dev, v, k::Int, s_buf
    )
    TR = real(scalartype(v))
    β = TR(_qp_norm(w))
    return w, α, β
end

function _reorthogonalize_offloaded!(
        mode, style, ::Union{KrylovKit.ClassicalGramSchmidt2, KrylovKit.ModifiedGramSchmidt2},
        w, α, βold_ref, V_host, q_dev, v, k::Int, s_buf
    )
    TR = real(scalartype(v))
    w, dα = _reorth_one!(mode, style, w, V_host, q_dev, v, k, s_buf)
    α += dα
    β = TR(_qp_norm(w))
    return w, α, β
end

function _reorthogonalize_offloaded!(
        mode, style, orth::Union{KrylovKit.ClassicalGramSchmidtIR, KrylovKit.ModifiedGramSchmidtIR},
        w, α, βold_ref, V_host, q_dev, v, k::Int, s_buf
    )
    TR = real(scalartype(v))
    β = TR(_qp_norm(w))
    nold = mode === Val(:init) ? βold_ref : sqrt(abs2(β) + abs2(α) + abs2(βold_ref))
    while eps(one(β)) < β < orth.η * nold
        nold = β
        w, dα = _reorth_one!(mode, style, w, V_host, q_dev, v, k, s_buf)
        α += dα
        β = TR(_qp_norm(w))
    end
    return w, α, β
end

function _lanczos_step_offloaded!(
        style, orth, w, v_prev, v, βold, V_host, q_dev, k::Int, s_buf
    )
    w, α = _lanczos_three_term!(style, w, v_prev, v, βold)
    return _reorthogonalize_offloaded!(
        Val(:expand), style, orth, w, α, βold, V_host, q_dev, v, k, s_buf
    )
end

# Dedicated loop body so `with_verbosity` closure captures only immutable bindings (zero `Core.Box`).
# Peak-VRAM invariant: before every `op(v)` call, all previous Krylov vectors and staging buffers
# are explicitly freed on device (`_free_qp_xs!`) and their host copy lives in `V_host` / `v_prev_host`.
# Thus during `op(v)` ONLY `v` and the output `w = op(v)` occupy device memory (2 QPs instead of 4-6).
function _run_lanczos_offloaded_loop!(
        op, v::Q, w::Q, β::TR, αs::Vector{TR}, βs::Vector{TR},
        V_host, v_prev_host, s_buf, alg::TaSK, tol_eff::Float64,
        style, keep_all_host::Bool
    ) where {Q <: MPSKit.QP, TR <: Real}
    orth = alg.orth
    log = IterLog("TaSK")
    @log_initialization loginit!(log, _lowest_ritz_tridiag(αs, βs)...)
    while length(αs) < alg.krylovdim && β >= tol_eff
        βold = β
        rmul!(w, inv(βold))
        # Release the previous basis vector `v` from device BEFORE calling `op(w)`:
        # its host copy is already in `V_host[end]` (when `keep_all_host`) or `v_prev_host`.
        if !keep_all_host
            v_prev_host = _offload_xs_to_host(v)
        end
        _free_qp_xs!(v)
        v = w
        k = length(αs) + 1
        if keep_all_host
            push!(V_host, _offload_xs_to_host(v))
        end
        w = op(v)
        # Allocate a single transient device staging buffer after `op(v)` has released its
        # sweep scratch, stage `V[k-1]` (and `V[1..k-2]` during reorth), then free it immediately
        # so the next `op(v)` starts with zero stale QP buffers on the device.
        q_dev = similar(v)
        prev_buf = keep_all_host ? V_host[k - 1] : v_prev_host
        _stage_host_to_qp!(q_dev, prev_buf)
        w, α_k, β = _lanczos_step_offloaded!(style, orth, w, q_dev, v, βold, V_host, q_dev, k, s_buf)
        _free_qp_xs!(q_dev)
        _check_hermitian(α_k, βold, β)
        push!(αs, TR(real(α_k)))
        push!(βs, β)
        @log_iteration logiter!(log, length(αs), _lowest_ritz_tridiag(αs, βs)...)
    end
    @log_convergence logfinish!(log, length(αs), _lowest_ritz_tridiag(αs, βs)...)
    _free_qp_xs!(w)
    return v
end

function _task_lanczos_offloaded(
        op, phi_norm::MPSKit.QP, alg::TaSK, tol_eff::Float64,
        total_b0::Real, expval::Number, store_basis::Bool
    )
    orth = alg.orth
    style = _orth_style(orth)

    # Step 1: mirrors KrylovKit.initialize(LanczosIterator(...)) while holding only (v, w) on device.
    β₀ = real(scalartype(phi_norm))(_qp_norm(phi_norm))
    w = op(phi_norm)
    v = if typeof(w) === typeof(phi_norm)
        rmul!(phi_norm, inv(β₀))
    else
        v_prom = zerovector(w)
        inv_β₀ = convert(scalartype(w), inv(β₀))
        for (dst, src) in zip(v_prom.Xs, phi_norm.Xs)
            VectorInterface.scale!(dst, _ensure_gpu_eltype(src, scalartype(dst)), inv_β₀)
        end
        _free_qp_xs!(phi_norm)
        v_prom
    end
    rmul!(w, inv(β₀))

    TS = scalartype(v)
    TR = real(TS)
    TC = complex(TR)

    βold_init = orth isa Union{KrylovKit.ClassicalGramSchmidtIR, KrylovKit.ModifiedGramSchmidtIR} ?
        TR(_qp_norm(w)) : zero(TR)
    α = inner(v, w)
    w = add!!(w, v, -α)
    s_buf = TS[]
    w, α, β = _reorthogonalize_offloaded!(
        Val(:init), style, orth, w, α, βold_init, nothing, nothing, v, 1, s_buf
    )
    _check_hermitian(α, zero(β), β)

    αs = TR[TR(real(α))]
    βs = TR[β]
    sizehint!(αs, alg.krylovdim)
    sizehint!(βs, alg.krylovdim)

    need_reorth = orth isa KrylovKit.Reorthogonalizer
    keep_all_host = need_reorth || store_basis
    V_host = Vector{Vector{Vector{TS}}}()
    sizehint!(V_host, keep_all_host ? alg.krylovdim : 1)
    v1_host = _offload_xs_to_host(v)
    push!(V_host, v1_host)

    v_final = let op = op, v = v, w = w, β = β, αs = αs, βs = βs,
            V_host = V_host, v_prev_host = v1_host, s_buf = s_buf, alg = alg, tol_eff = tol_eff,
            style = style, keep_all_host = keep_all_host
        with_verbosity(; alg.verbosity) do
            _run_lanczos_offloaded_loop!(
                op, v, w, β, αs, βs, V_host, v_prev_host, s_buf, alg, tol_eff, style, keep_all_host
            )
        end
    end

    if length(βs) == length(αs)
        pop!(βs)
    end

    T_kr = SymTridiagonal(αs, βs)
    F = eigen(T_kr)
    energies = F.values
    b0_out = TR(total_b0)
    weights = (b0_out^2) .* abs2.(F.vectors[1, :])

    if store_basis
        host_tpl = _to_host_template(v_final)
        _free_qp_xs!(v_final)
        basis_host = [_wrap_host_qp(host_tpl, bufs) for bufs in V_host]
        return TaSKResult(energies, weights, T_kr, b0_out, TC(expval), basis_host[1], basis_host)
    else
        # Reuse `v_final`'s device buffers to return normalized phi0 on device without extra VRAM.
        phi1_dev = length(αs) == 1 ? v_final : _stage_host_to_qp!(v_final, V_host[1])
        return TaSKResult(energies, weights, T_kr, b0_out, TC(expval), phi1_dev, typeof(phi1_dev)[])
    end
end
