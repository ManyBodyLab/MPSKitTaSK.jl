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
staging buffer during reorthogonalization, keeping at most 4 working quasiparticle vectors on the
device. If `store_basis = true`, the returned `basis` (and `phi0`) hold host-backed `Xs` tensors
so the full basis remains in host RAM; if `store_basis = false`, `basis` is empty and `phi0`
remains device-backed. When `phi0` already resides in host memory, `offload_basis = true`
delegates directly to the standard `KrylovKit.LanczosIterator` path without extra copies.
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
        offload_basis::Bool = false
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
            phi0_host = _wrap_host_qp(phi0, _offload_xs_to_host(phi0))
            return TaSKResult(TR[], TR[], SymTridiagonal(TR[], TR[]), TR(b0 * n0), TC(expval), phi0_host, [phi0_host])
        end
        return TaSKResult(TR[], TR[], SymTridiagonal(TR[], TR[]), TR(b0 * n0), TC(expval), phi0, store_basis ? [phi0] : typeof(phi0)[])
    end

    phi_norm = copy(phi0)
    rmul!(phi_norm, inv(TR(n0)))
    total_b0 = TR(b0 * n0)

    E = MPSKit.effective_excitation_renormalization_energy(H, phi_norm, lenvs, renvs)
    H_eff = MPSKit.EffectiveExcitationHamiltonian(H, lenvs, renvs, E)
    backend_eff = _effective_backend(alg.backend, phi0)
    op = _ExcitationOp(H_eff, alg.alg_environments, backend_eff)
    tol_eff = TR === Float64 ? alg.tol : max(alg.tol, Float64(eps(TR)^(3 / 4)))

    if offload_basis && !_is_host_qp(phi_norm)
        return _task_lanczos_offloaded(
            op, phi_norm, alg, tol_eff, total_b0, TC(expval), store_basis
        )
    end

    iter = KrylovKit.LanczosIterator(op, phi_norm, alg.orth)
    log = IterLog("TaSK")
    fact = with_verbosity(; alg.verbosity) do
        fact = KrylovKit.initialize(iter)
        @log_initialization loginit!(log, _lowest_ritz(fact)...)
        while length(fact) < alg.krylovdim && KrylovKit.normres(fact) >= tol_eff
            fact = KrylovKit.expand!(iter, fact)
            @log_iteration logiter!(log, length(fact), _lowest_ritz(fact)...)
        end
        @log_convergence logfinish!(log, length(fact), _lowest_ritz(fact)...)
        return fact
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

@inline function _check_hermitian(α, scale_n)
    abs(imag(α)) <= sqrt(max(eps(scale_n), eps(one(scale_n)))) ||
        error("operator does not appear to be hermitian: $(imag(α)) vs $scale_n")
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

# Full MGS pass against `V[1..k]` using a single reusable device staging buffer `q_dev`
# for `V_host[1..k-2]` and the already-resident device vectors `v_prev = V[k-1]`, `v = V[k]`.
function _mgs_pass_offloaded!(w, V_host, q_dev, v_prev, v, k::Int)
    @inbounds for j in 1:(k - 2)
        _stage_host_to_qp!(q_dev, V_host[j])
        s = inner(q_dev, w)
        w = add!!(w, q_dev, -s)
    end
    sp = inner(v_prev, w)
    w = add!!(w, v_prev, -sp)
    sv = inner(v, w)
    w = add!!(w, v, -sv)
    return w, sv
end

function _cgs_pass_offloaded!(w, V_host, q_dev, v_prev, v, k::Int, s_buf::Vector)
    resize!(s_buf, k)
    @inbounds for j in 1:(k - 2)
        _stage_host_to_qp!(q_dev, V_host[j])
        s_buf[j] = inner(q_dev, w)
    end
    @inbounds s_buf[k - 1] = inner(v_prev, w)
    @inbounds s_buf[k] = inner(v, w)
    @inbounds for j in 1:(k - 2)
        _stage_host_to_qp!(q_dev, V_host[j])
        w = add!!(w, q_dev, -s_buf[j])
    end
    @inbounds w = add!!(w, v_prev, -s_buf[k - 1])
    @inbounds w = add!!(w, v, -s_buf[k])
    return w, @inbounds(s_buf[k])
end

_lanczos_init_reorth!(
    w, v, α, β, βold, ::Union{KrylovKit.ClassicalGramSchmidt, KrylovKit.ModifiedGramSchmidt}
) = (w, α, β)

function _lanczos_init_reorth!(
        w, v, α, β, βold, ::Union{KrylovKit.ClassicalGramSchmidt2, KrylovKit.ModifiedGramSchmidt2}
    )
    TR = real(scalartype(v))
    dα = inner(v, w)
    _check_hermitian(dα, hypot(dα, β))
    α += dα
    w = add!!(w, v, -dα)
    β = TR(_qp_norm(w))
    return w, α, β
end

function _lanczos_init_reorth!(
        w, v, α, β, βold, orth::Union{KrylovKit.ClassicalGramSchmidtIR, KrylovKit.ModifiedGramSchmidtIR}
    )
    TR = real(scalartype(v))
    while eps(one(β)) < β < orth.η * βold
        βold = β
        dα = inner(v, w)
        _check_hermitian(dα, hypot(dα, β))
        α += dα
        w = add!!(w, v, -dα)
        β = TR(_qp_norm(w))
    end
    return w, α, β
end

function _lanczos_init_reorth!(w, v, α, β, βold, orth)
    throw(ArgumentError("offload_basis = true does not support orthogonalizer of type $(typeof(orth))"))
end

function _lanczos_step_offloaded!(
        w, v_prev, v, βold, V_host, q_dev, k::Int, ::KrylovKit.ClassicalGramSchmidt, s_buf
    )
    TS = scalartype(v)
    TR = real(TS)
    α = inner(v, w)
    w = add!!(w, v_prev, -convert(TS, βold))
    w = add!!(w, v, -α)
    β = TR(_qp_norm(w))
    return w, α, β
end

function _lanczos_step_offloaded!(
        w, v_prev, v, βold, V_host, q_dev, k::Int, ::KrylovKit.ModifiedGramSchmidt, s_buf
    )
    TS = scalartype(v)
    TR = real(TS)
    w = add!!(w, v_prev, -convert(TS, βold))
    α = inner(v, w)
    w = add!!(w, v, -α)
    β = TR(_qp_norm(w))
    return w, α, β
end

function _lanczos_step_offloaded!(
        w, v_prev, v, βold, V_host, q_dev, k::Int, ::KrylovKit.ClassicalGramSchmidt2, s_buf
    )
    TS = scalartype(v)
    TR = real(TS)
    α = inner(v, w)
    w = add!!(w, v_prev, -convert(TS, βold))
    w = add!!(w, v, -α)
    w, s_last = _cgs_pass_offloaded!(w, V_host, q_dev, v_prev, v, k, s_buf)
    α += s_last
    β = TR(_qp_norm(w))
    return w, α, β
end

function _lanczos_step_offloaded!(
        w, v_prev, v, βold, V_host, q_dev, k::Int, ::KrylovKit.ModifiedGramSchmidt2, s_buf
    )
    TS = scalartype(v)
    TR = real(TS)
    w = add!!(w, v_prev, -convert(TS, βold))
    α = inner(v, w)
    w = add!!(w, v, -α)
    w, s_last = _mgs_pass_offloaded!(w, V_host, q_dev, v_prev, v, k)
    α += s_last
    β = TR(_qp_norm(w))
    return w, α, β
end

function _lanczos_step_offloaded!(
        w, v_prev, v, βold, V_host, q_dev, k::Int, orth::KrylovKit.ClassicalGramSchmidtIR, s_buf
    )
    TS = scalartype(v)
    TR = real(TS)
    α = inner(v, w)
    w = add!!(w, v_prev, -convert(TS, βold))
    w = add!!(w, v, -α)
    ab2 = abs2(α) + abs2(βold)
    β = TR(_qp_norm(w))
    nold = sqrt(abs2(β) + ab2)
    while eps(one(β)) < β < orth.η * nold
        nold = β
        w, s_last = _cgs_pass_offloaded!(w, V_host, q_dev, v_prev, v, k, s_buf)
        α += s_last
        β = TR(_qp_norm(w))
    end
    return w, α, β
end

function _lanczos_step_offloaded!(
        w, v_prev, v, βold, V_host, q_dev, k::Int, orth::KrylovKit.ModifiedGramSchmidtIR, s_buf
    )
    TS = scalartype(v)
    TR = real(TS)
    w = add!!(w, v_prev, -convert(TS, βold))
    α = inner(v, w)
    w = add!!(w, v, -α)
    ab2 = abs2(α) + abs2(βold)
    β = TR(_qp_norm(w))
    nold = sqrt(abs2(β) + ab2)
    while eps(one(β)) < β < orth.η * nold
        nold = β
        w, s_last = _mgs_pass_offloaded!(w, V_host, q_dev, v_prev, v, k)
        α += s_last
        β = TR(_qp_norm(w))
    end
    return w, α, β
end

function _lanczos_step_offloaded!(
        w, v_prev, v, βold, V_host, q_dev, k::Int, orth, s_buf
    )
    throw(ArgumentError("offload_basis = true does not support orthogonalizer of type $(typeof(orth))"))
end

function _task_lanczos_offloaded(
        op, phi_norm::MPSKit.QP, alg::TaSK, tol_eff::Float64,
        total_b0::Real, expval::Number, store_basis::Bool
    )
    orth = alg.orth
    if !(
            orth isa Union{
                KrylovKit.ClassicalGramSchmidt, KrylovKit.ModifiedGramSchmidt,
                KrylovKit.ClassicalGramSchmidt2, KrylovKit.ModifiedGramSchmidt2,
                KrylovKit.ClassicalGramSchmidtIR, KrylovKit.ModifiedGramSchmidtIR,
            }
        )
        throw(ArgumentError("offload_basis = true does not support orthogonalizer of type $(typeof(orth))"))
    end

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
        v_prom
    end
    rmul!(w, inv(β₀))

    TS = scalartype(v)
    TR = real(TS)
    TC = complex(TR)

    α = inner(v, w)
    _check_hermitian(α, abs(α))
    βold_init = TR(_qp_norm(w))
    w = add!!(w, v, -α)
    β = TR(_qp_norm(w))
    w, α, β = _lanczos_init_reorth!(w, v, α, β, βold_init, orth)

    αs = TR[TR(real(α))]
    βs = TR[β]
    sizehint!(αs, alg.krylovdim)
    sizehint!(βs, alg.krylovdim)

    need_reorth = orth isa KrylovKit.Reorthogonalizer
    keep_all_host = need_reorth || store_basis
    V_host = Vector{Vector{Vector{TS}}}()
    sizehint!(V_host, keep_all_host ? alg.krylovdim : 1)
    push!(V_host, _offload_xs_to_host(v))

    q_dev = nothing
    s_buf = TS[]
    v_prev = v

    log = IterLog("TaSK")
    with_verbosity(; alg.verbosity) do
        @log_initialization loginit!(log, _lowest_ritz_tridiag(αs, βs)...)
        while length(αs) < alg.krylovdim && β >= tol_eff
            βold = β
            rmul!(w, inv(βold))
            v_prev = v
            v = w
            k = length(αs) + 1
            if keep_all_host
                push!(V_host, _offload_xs_to_host(v))
            end
            if need_reorth && k >= 3 && isnothing(q_dev)
                q_dev = similar(v)
            end
            w = op(v)
            w, α_k, β = _lanczos_step_offloaded!(w, v_prev, v, βold, V_host, q_dev, k, orth, s_buf)
            _check_hermitian(α_k, hypot(α_k, β, βold))
            push!(αs, TR(real(α_k)))
            push!(βs, β)
            @log_iteration logiter!(log, length(αs), _lowest_ritz_tridiag(αs, βs)...)
        end
        @log_convergence logfinish!(log, length(αs), _lowest_ritz_tridiag(αs, βs)...)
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
        basis_host = [_wrap_host_qp(v, bufs) for bufs in V_host]
        return TaSKResult(energies, weights, T_kr, b0_out, TC(expval), basis_host[1], basis_host)
    else
        # Reuse an existing device buffer to return normalized phi0 on device without extra VRAM.
        phi1_dev = if length(αs) == 1
            v
        elseif length(αs) == 2
            v_prev
        elseif !isnothing(q_dev)
            _stage_host_to_qp!(q_dev, V_host[1])
        else
            _stage_host_to_qp!(v, V_host[1])
        end
        return TaSKResult(energies, weights, T_kr, b0_out, TC(expval), phi1_dev, typeof(phi1_dev)[])
    end
end
