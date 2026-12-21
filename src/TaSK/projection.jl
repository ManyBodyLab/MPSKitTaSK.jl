# Projection of local operators and MPOs onto the quasiparticle tangent space of a finite MPS


"""
    _set_qp_from_3leg!(qp::MPSKit.LeftGaugedQP, i::Int, ϕ::MPSKit.MPSTensor, [backend])

Project a 3-leg tensor `ϕ` (V_left ⊗ V_phys ← V_right) onto `qp.VLs[i]` and store in `qp.Xs[i]`.
"""
function _set_qp_from_3leg!(
        qp::MPSKit.LeftGaugedQP, i::Int, ϕ::MPSKit.MPSTensor,
        backend = _effective_backend(MPSKit.Defaults.backend(), qp)
    )
    dim(space(qp.Xs[i])) == 0 && return qp
    T_eff = scalartype(qp.Xs[i])
    VL_e = _ensure_gpu_eltype(qp.VLs[i], T_eff)
    ϕ_e = _ensure_gpu_eltype(ϕ, T_eff)
    if _is_bosonic(ϕ_e)
        @tensor backend = backend X_2leg[-1; -2] := conj(VL_e[1 2; -1]) * ϕ_e[1 2; -2]
        u = ones(TensorKit.storagetype(qp.Xs[i]), space(qp.Xs[i], 2)')
        @tensor backend = backend qp.Xs[i][-1; -2 -3] = X_2leg[-1; -3] * conj(u[-2])
    else
        @plansor backend = backend X_2leg[-1; -2] := conj(VL_e[1 2; -1]) * ϕ_e[1 2; -2]
        u = ones(TensorKit.storagetype(qp.Xs[i]), space(qp.Xs[i], 2)')
        @plansor backend = backend qp.Xs[i][-1; -2 -3] = X_2leg[-1; -3] * conj(u[-2])
    end
    return qp
end

"""
    _set_qp_from_4leg!(qp::MPSKit.LeftGaugedQP, i::Int, ϕ, [backend])

Project a 4-leg tensor `ϕ` (V_left ⊗ V_phys ← V_util ⊗ V_right) onto `qp.VLs[i]` and store in `qp.Xs[i]`.
"""
function _set_qp_from_4leg!(
        qp::MPSKit.LeftGaugedQP, i::Int, ϕ::AbstractTensorMap,
        backend = _effective_backend(MPSKit.Defaults.backend(), qp)
    )
    dim(space(qp.Xs[i])) == 0 && return qp
    T_eff = scalartype(qp.Xs[i])
    VL_e = _ensure_gpu_eltype(qp.VLs[i], T_eff)
    ϕ_e = _ensure_gpu_eltype(ϕ, T_eff)
    if _is_bosonic(ϕ_e)
        @tensor backend = backend qp.Xs[i][-1; -2 -3] = conj(VL_e[1 2; -1]) * ϕ_e[1 2; -2 -3]
    else
        @plansor backend = backend qp.Xs[i][-1; -2 -3] = conj(VL_e[1 2; -1]) * ϕ_e[1 2; -2 -3]
    end
    return qp
end

# Concrete function barriers so `@tensor` / `@plansor` never specialize on `Any` / `Union` accumulators.
function _contract_left_env(AL::AbstractTensorMap, Φ::AbstractTensorMap, backend)
    T_eff = promote_type(scalartype(AL), scalartype(Φ))
    AL_e = _ensure_gpu_eltype(AL, T_eff)
    Φ_e = _ensure_gpu_eltype(Φ, T_eff)
    if _is_bosonic(AL_e)
        return @tensor backend = backend J[-1; -2 -3] := conj(AL_e[1 2; -1]) * Φ_e[1 2; -2 -3]
    end
    return @plansor backend = backend J[-1; -2 -3] := conj(AL_e[1 2; -1]) * Φ_e[1 2; -2 -3]
end
function _propagate_right(Z::AbstractTensorMap, AR::AbstractTensorMap, backend)
    T_eff = promote_type(scalartype(Z), scalartype(AR))
    Z_e = _ensure_gpu_eltype(Z, T_eff)
    AR_e = _ensure_gpu_eltype(AR, T_eff)
    if _is_bosonic(AR_e)
        return @tensor backend = backend ϕ_prop[-1 -2; -3 -4] := Z_e[-1; -3 1] * AR_e[1 -2; -4]
    end
    return @plansor backend = backend ϕ_prop[-1 -2; -3 -4] := Z_e[-1; -3 1] * AR_e[1 -2; -4]
end

_op_is_complex(op::TensorMap) = scalartype(op) <: Complex && !_all_zero_imag(op.data)
_op_is_complex(op::AbstractTensorMap) = scalartype(op) <: Complex
_op_is_complex(op::LocalMPO) = any(_op_is_complex, op.Ws)
_op_is_complex(::Nothing) = false

function _realify_if_exact(op::TensorMap{T}) where {T <: Complex}
    _all_zero_imag(op.data) && return _convert_storage(op, op, real(T))
    return op
end
_realify_if_exact(op) = op

function _normalize_amplitudes(amplitudes, n_ops::Int, ::Type{TS}) where {TS <: Number}
    TR = real(TS)
    if isnothing(amplitudes)
        return ones(TS, n_ops)
    end
    length(amplitudes) == n_ops || throw(DimensionMismatch("Expected $n_ops amplitudes, got $(length(amplitudes))"))
    if TS <: Complex
        return amplitudes isa Vector{TS} ? amplitudes : collect(TS, amplitudes)
    elseif eltype(amplitudes) <: Real
        return amplitudes isa Vector{TR} ? amplitudes : collect(TR, amplitudes)
    elseif all(_is_zero_imag, amplitudes)
        return TR[TR(real(a)) for a in amplitudes]
    else
        return collect(complex(TR), amplitudes)
    end
end

# zero tensors `ϕ[l p; u r]` matching the parametrization of `qp.Xs[pos]`
_zero_util_tensor(qp, gs, pos, TC) =
    zeros(TensorKit.similarstoragetype(gs.AC[pos], TC), codomain(gs.AC[pos]) ← domain(qp.Xs[pos]))

# excitation sector of the first operator in `ops`
function _ops_sector(ops)
    i = findfirst(!isnothing, ops)
    isnothing(i) && throw(ArgumentError("no operator given"))
    return _excitation_sector(local_mpo(ops[i]))
end

"""
    project_tangent!(
        qp::MPSKit.FiniteQP, ops::AbstractVector, gs::MPSKit.AbstractFiniteMPS = qp.right_gs;
        amplitudes = nothing, kwargs...
    ) -> (qp, expval)

In-place projection of `∑ℓ amplitudes[ℓ] * ops[ℓ] |gs⟩` onto the 1-site tangent space `qp::FiniteQP`,
where `ops[ℓ]` acts on the sites `ℓ, …, ℓ + N - 1`.
Arbitrary N-site operators are supported by decomposing them into local MPOs (see [`local_mpo`](@ref)).
If `qp` has real scalar type and any amplitude or operator has a non-zero imaginary part,
`qp` is promoted to `complex(scalartype(qp))` before projection.
"""
function project_tangent!(
        qp::MPSKit.FiniteQP, ops::AbstractVector, gs::MPSKit.AbstractFiniteMPS = qp.right_gs;
        amplitudes = nothing,
        kwargs...
    )
    L = length(gs)
    n_ops = length(ops)
    n_ops <= L || throw(DimensionMismatch("Expected at most $L operators for FiniteMPS of length $L, got $n_ops"))
    TS = scalartype(gs)
    amps = _normalize_amplitudes(amplitudes, n_ops, TS)
    needs_complex = (scalartype(qp) <: Complex) || (scalartype(qp.left_gs) <: Complex) ||
        (eltype(amps) <: Complex) || (TS <: Complex) || any(
        s -> !isnothing(ops[s]) && !iszero(amps[s]) && _op_is_complex(ops[s]),
        1:n_ops,
    )
    if needs_complex
        TC = complex(real(TS))
        qp_eff = scalartype(qp) === TC ? qp : zerovector(qp, TC)
        amps_eff = eltype(amps) === TC ? amps : collect(TC, amps)
        return _project_tangent!(qp_eff, ops, gs, amps_eff, TC)
    end
    TR = real(TS)
    qp_eff = scalartype(qp) === TR ? qp : zerovector(qp, TR)
    amps_eff = eltype(amps) === TR ? amps : collect(TR, amps)
    res = _project_tangent!(qp_eff, ops, gs, amps_eff, TR)
    if isnothing(res)
        TC = complex(TR)
        return _project_tangent!(zerovector(qp, TC), ops, gs, collect(TC, amps_eff), TC)
    end
    return res
end

# Concrete function barrier per operator so `_realify_if_exact` and `_local_op_projection`
# never union-split `@tensor`/`@plansor` accumulation.
function _accumulate_local_projection!(
        ϕ_locs, Js, has_J::AbstractVector{Bool}, qp::MPSKit.FiniteQP, Φs::AbstractVector, loc_ev::Number,
        s::Int, e::Int, amp::TC, gs::MPSKit.AbstractFiniteMPS, ::Type{TC}, backend, istriv::Bool
    ) where {TC <: Number}
    if TC <: Real && scalartype(eltype(Φs)) <: Complex
        return nothing
    end
    ev = istriv ? amp * TC(loc_ev) : zero(TC)
    for (i, Φ) in enumerate(Φs)
        ℓ = s + i - 1
        Φ_cur = Φ
        if istriv
            Φ_cur = add!!(Φ, _ensure_gpu_eltype(_with_util(gs.AC[ℓ], Φ), scalartype(Φ)), -loc_ev)
            Φ_cur !== Φ && _free_gpu_tensor!(Φ)
        end
        Φ_e = _ensure_gpu_eltype(Φ_cur, TC)
        ϕ_old = ϕ_locs[ℓ]
        ϕ_new = add!!(ϕ_old, Φ_e, amp)
        ϕ_new !== ϕ_old && _free_gpu_tensor!(ϕ_old)
        ϕ_locs[ℓ] = ϕ_new
        Φ_e !== Φ_cur && _free_gpu_tensor!(Φ_e)
        if ℓ == e
            J = _contract_left_env(qp.left_gs.AL[ℓ], Φ_cur, backend)
            J_e = _ensure_gpu_eltype(J, TC)
            J_scaled = scale!!(J_e, amp)
            J_e !== J && _free_gpu_tensor!(J)
            J_scaled !== J_e && _free_gpu_tensor!(J_e)
            if has_J[ℓ]
                J_old = Js[ℓ]
                J_new = add!!(J_old, J_scaled)
                J_new !== J_old && _free_gpu_tensor!(J_old)
                _free_gpu_tensor!(J_scaled)
                Js[ℓ] = J_new
            else
                Js[ℓ] = J_scaled
                has_J[ℓ] = true
            end
        end
        _free_gpu_tensor!(Φ_cur)
    end
    return ev
end

function _project_tangent_step!(
        ϕ_locs, Js, has_J::AbstractVector{Bool}, qp::MPSKit.FiniteQP, op, s::Int, amp::TC,
        gs::MPSKit.AbstractFiniteMPS, ::Type{TC}, backend, istriv::Bool
    ) where {TC <: Number}
    Ws = local_mpo(op)
    L = length(gs)
    e = s + length(Ws) - 1
    e <= L || throw(ArgumentError("operator at site $s acts on $(length(Ws)) sites and exceeds the chain of length $L"))
    Φs, loc_ev = _local_op_projection(Ws, gs, s, qp.left_gs)
    return _accumulate_local_projection!(ϕ_locs, Js, has_J, qp, Φs, loc_ev, s, e, amp, gs, TC, backend, istriv)
end

function _project_tangent!(
        qp::MPSKit.FiniteQP, ops::AbstractVector, gs::MPSKit.AbstractFiniteMPS,
        amps::Vector{TC}, ::Type{TC}
    ) where {TC <: Number}
    L = length(gs)
    n_ops = length(ops)
    istriv = MPSKit.istrivial(qp)
    backend = _effective_backend(MPSKit.Defaults.backend(), qp)
    ϕ_locs = [_zero_util_tensor(qp, gs, ℓ, TC) for ℓ in 1:L]
    J_type = eltype(qp.Xs)
    Js = Vector{J_type}(undef, L)
    has_J = falses(L)
    expval = zero(TC)

    for s in 1:n_ops
        op = ops[s]
        (isnothing(op) || iszero(amps[s])) && continue
        op_clean = TC <: Real ? _realify_if_exact(op) : op
        ev_s = _project_tangent_step!(ϕ_locs, Js, has_J, qp, op_clean, s, amps[s], gs, TC, backend, istriv)
        isnothing(ev_s) && return nothing
        expval += ev_s
    end

    ℓ0 = findfirst(has_J)
    if isnothing(ℓ0)
        for ℓ in 1:L
            _set_qp_from_4leg!(qp, ℓ, ϕ_locs[ℓ], backend)
            _free_gpu_tensor!(ϕ_locs[ℓ])
        end
    else
        for ℓ in 1:(ℓ0 - 1)
            _set_qp_from_4leg!(qp, ℓ, ϕ_locs[ℓ], backend)
            _free_gpu_tensor!(ϕ_locs[ℓ])
        end
        _set_qp_from_4leg!(qp, ℓ0, ϕ_locs[ℓ0], backend)
        _free_gpu_tensor!(ϕ_locs[ℓ0])
        Z = Js[ℓ0]
        for ℓ in (ℓ0 + 1):L
            ϕ_prop = _propagate_right(Z, gs.AR[ℓ], backend)
            ϕ_tot = add!!(ϕ_locs[ℓ], ϕ_prop)
            _set_qp_from_4leg!(qp, ℓ, ϕ_tot, backend)
            _free_gpu_tensor!(ϕ_tot)
            if ϕ_tot !== ϕ_locs[ℓ]
                _free_gpu_tensor!(ϕ_locs[ℓ])
            end
            if ℓ < L
                Z_prop = _contract_left_env(qp.left_gs.AL[ℓ], ϕ_prop, backend)
                _free_gpu_tensor!(ϕ_prop)
                _free_gpu_tensor!(Z)
                if has_J[ℓ]
                    Z_next = add!!(Js[ℓ], Z_prop)
                    if Z_next !== Js[ℓ]
                        _free_gpu_tensor!(Js[ℓ])
                    end
                    _free_gpu_tensor!(Z_prop)
                    Z = Z_next
                else
                    Z = Z_prop
                end
            else
                _free_gpu_tensor!(ϕ_prop)
                _free_gpu_tensor!(Z)
            end
        end
    end
    for ℓ in 1:L
        if has_J[ℓ] && (isnothing(ℓ0) || ℓ < ℓ0 || ℓ == L)
            _free_gpu_tensor!(Js[ℓ])
        end
    end

    return qp, expval
end

"""
    project_tangent(ops::AbstractVector, gs::MPSKit.AbstractFiniteMPS; amplitudes=nothing, left_gs=gs, sector=nothing, kwargs...)

Project a vector of local operators `ops` onto the finite quasiparticle tangent space of `gs`.
"""
function project_tangent(
        ops::AbstractVector, gs::MPSKit.AbstractFiniteMPS;
        amplitudes = nothing,
        left_gs::MPSKit.AbstractFiniteMPS = gs,
        sector = nothing,
        kwargs...
    )
    TR = real(scalartype(gs))
    qp0 = MPSKit.LeftGaugedQP(zero, left_gs, gs; sector = isnothing(sector) ? _ops_sector(ops) : sector)
    qp, expval = project_tangent!(qp0, ops, gs; amplitudes = amplitudes)
    b0 = TR(_qp_norm(qp))
    if b0 > 0
        rmul!(qp, inv(b0))
    end
    return qp, b0, expval
end

"""
    project_tangent(op, site::Int, gs::MPSKit.AbstractFiniteMPS; amplitude=1.0, left_gs=gs, sector=nothing, kwargs...)

Project a single local operator `op` situated at `site` onto the tangent space of `gs`.
"""
function project_tangent(
        op, site::Int, gs::MPSKit.AbstractFiniteMPS;
        amplitude::Number = 1.0,
        left_gs::MPSKit.AbstractFiniteMPS = gs,
        sector = nothing,
        kwargs...
    )
    L = length(gs)
    TR = real(scalartype(gs))
    n_ops = L - _nsites(op) + 1
    1 <= site <= n_ops || throw(BoundsError(1:n_ops, site))
    ops = Vector{Union{Nothing, typeof(op)}}(nothing, n_ops)
    ops[site] = op
    TA = (scalartype(gs) <: Complex || !_is_zero_imag(amplitude)) ? complex(TR) : TR
    amps = zeros(TA, n_ops)
    amps[site] = TA <: Real ? TA(real(amplitude)) : TA(amplitude)
    return project_tangent(ops, gs; amplitudes = amps, left_gs = left_gs, sector = sector)
end

# site-resolved projection of a single operator (or weighted collection) onto a finite MPS,
# used by the unified entry point when no momentum is given
function _project_tangent_sites(
        op, gs::MPSKit.AbstractFiniteMPS;
        site::Union{Nothing, Int} = nothing,
        amplitude::Number = 1.0,
        amplitudes = nothing,
        coeffs = amplitudes,
        left_gs::MPSKit.AbstractFiniteMPS = gs,
        sector = nothing,
        kwargs...
    )
    amps = !isnothing(amplitudes) ? amplitudes : coeffs
    if !isnothing(amps)
        amps_norm = _normalize_amplitudes(amps, length(amps), scalartype(gs))
        ops = fill(op, length(amps_norm))
        return project_tangent(ops, gs; amplitudes = amps_norm, left_gs = left_gs, sector = sector)
    end
    n_ops = length(gs) - _nsites(op) + 1
    pos_val = isnothing(site) ? cld(n_ops, 2) : site
    return project_tangent(op, pos_val, gs; amplitude = amplitude, left_gs = left_gs, sector = sector)
end

function _momentum_amplitudes(amps, momentum::Real, L::Int, ::Type{TS}) where {TS <: Number}
    n = length(amps)
    TR = real(TS)
    m_int = round(Int, momentum * L / (2π))
    m_mod = mod(m_int, L)
    if m_mod == 0
        return _normalize_amplitudes(amps, n, TS)
    elseif iseven(L) && m_mod == L ÷ 2
        amps_norm = _normalize_amplitudes(amps, n, TS)
        return [isodd(j) ? -amps_norm[j] : amps_norm[j] for j in 1:n]
    else
        TC = complex(TR)
        amps_c = collect(TC, amps)
        return [amps_c[j] * TC(cis(Float64(momentum) * j)) for j in 1:n]
    end
end

"""
    project_tangent(ops::AbstractVector, gs::MPSKit.AbstractFiniteMPS, momentum::Real; amplitudes=nothing, left_gs=gs, sector=nothing, kwargs...)

Project `∑ⱼ amplitudes[j] * exp(i k j) * ops[j] |gs⟩` at momentum `k = momentum` onto the finite
quasiparticle tangent space of `gs`. `k` must be a multiple of `2π / length(gs)`.
"""
function project_tangent(
        ops::AbstractVector, gs::MPSKit.AbstractFiniteMPS, momentum::Real;
        amplitudes = nothing,
        left_gs::MPSKit.AbstractFiniteMPS = gs,
        sector = nothing,
        kwargs...
    )
    L = length(gs)
    _check_finite_momentum(momentum, L)
    TR = real(scalartype(gs))
    n = length(ops)
    amps_in = isnothing(amplitudes) ? fill(TR(1.0 / sqrt(n)), n) : amplitudes
    length(amps_in) == n || throw(DimensionMismatch("Expected $n amplitudes, got $(length(amps_in))"))
    amps_k = _momentum_amplitudes(amps_in, momentum, L, scalartype(gs))
    return project_tangent(ops, gs; amplitudes = amps_k, left_gs = left_gs, sector = sector)
end

"""
    project_tangent(op, gs::MPSKit.AbstractFiniteMPS, momentum::Real; site=nothing, amplitude=1.0, amplitudes=nothing, left_gs=gs, sector=nothing, kwargs...)

Project an operator `op` at momentum `momentum` onto `gs::AbstractFiniteMPS`:
without `site`, `op` is placed on all possible positions with amplitude `amplitude / √N_ops`.
"""
function project_tangent(
        op, gs::MPSKit.AbstractFiniteMPS, momentum::Real;
        pos::Union{Nothing, Int} = nothing,
        site::Union{Nothing, Int} = pos,
        amplitude::Number = 1.0,
        amplitudes = nothing,
        coeffs = amplitudes,
        left_gs::MPSKit.AbstractFiniteMPS = gs,
        sector = nothing,
        envs = nothing,
        kwargs...
    )
    TR = real(scalartype(gs))
    amps_in = !isnothing(amplitudes) ? amplitudes : coeffs
    if !isnothing(amps_in)
        ops = fill(op, length(amps_in))
        return project_tangent(ops, gs, momentum; amplitudes = amps_in, left_gs = left_gs, sector = sector)
    end
    n_ops = length(gs) - _nsites(op) + 1
    ops = fill(op, n_ops)
    TA = (scalartype(gs) <: Complex || !_is_zero_imag(amplitude)) ? complex(TR) : TR
    amps = zeros(TA, n_ops)
    if isnothing(site)
        fill!(amps, TA <: Real ? TA(real(amplitude) / sqrt(n_ops)) : TA(amplitude / sqrt(n_ops)))
    else
        1 <= site <= n_ops || throw(BoundsError(1:n_ops, site))
        amps[site] = TA <: Real ? TA(real(amplitude)) : TA(amplitude)
    end
    return project_tangent(ops, gs, momentum; amplitudes = amps, left_gs = left_gs, sector = sector)
end

# an MPO on a finite chain fixes its own spatial structure: only zero momentum is meaningful
function project_tangent(
        O::Union{MPSKit.FiniteMPO, MPSKit.FiniteMPOHamiltonian}, gs::MPSKit.AbstractFiniteMPS, momentum::Real;
        kwargs...
    )
    isapprox(mod2pi(momentum + π) - π, 0; atol = 1.0e-8) ||
        throw(ArgumentError("an MPO on a finite chain can only be projected at zero momentum, got $momentum"))
    return project_tangent(O, gs; kwargs...)
end

function _check_finite_momentum(k::Real, L::Int)
    n = k * L / (2π)
    isapprox(n, round(n); atol = 1.0e-8) ||
        throw(ArgumentError("momentum $k of a finite MPS of length $L must be a multiple of 2π/$L"))
    return nothing
end

function _project_mpo_tangent!(
        qp::MPSKit.LeftGaugedQP, O_env, gs_env::MPSKit.AbstractFiniteMPS,
        left_gs_env::MPSKit.AbstractFiniteMPS, mpo_envs, backend, ::Type{TR}
    ) where {TR <: Real}
    is_real_qp = scalartype(qp) <: Real
    for ℓ in 1:length(gs_env)
        H_ac = MPSKit.AC_hamiltonian(ℓ, gs_env, O_env, left_gs_env, mpo_envs)
        ϕ = H_ac(gs_env.AC[ℓ])
        is_real_qp && scalartype(ϕ) <: Complex && return nothing
        _set_qp_from_3leg!(qp, ℓ, ϕ, backend)
    end
    T_qp = scalartype(qp)
    expval = if MPSKit.istrivial(qp)
        ev = MPSKit.expectation_value(gs_env, O_env, mpo_envs)
        T_qp <: Real ? T_qp(real(ev)) : T_qp(ev)
    else
        zero(T_qp)
    end
    b0 = TR(_qp_norm(qp))
    if b0 > 0
        rmul!(qp, inv(b0))
    end
    return qp, b0, expval
end

"""
    project_tangent(O::Union{MPSKit.FiniteMPO, MPSKit.FiniteMPOHamiltonian}, gs::MPSKit.AbstractFiniteMPS; left_gs=gs, sector=one(sectortype(gs)), envs=nothing, kwargs...)

Project an MPO or MPOHamiltonian onto the finite quasiparticle tangent space.
"""
function project_tangent(
        O::Union{MPSKit.FiniteMPO, MPSKit.FiniteMPOHamiltonian}, gs::MPSKit.AbstractFiniteMPS;
        left_gs::MPSKit.AbstractFiniteMPS = gs,
        sector = nothing,
        envs = nothing,
        kwargs...
    )
    TR = real(scalartype(gs))
    need_complex_envs = scalartype(O) <: Complex || _envs_is_complex(envs) ||
        scalartype(gs) <: Complex || scalartype(left_gs) <: Complex
    gs_env = (need_complex_envs && scalartype(gs) <: Real) ? complex(gs) : gs
    left_gs_env = if need_complex_envs && scalartype(left_gs) <: Real
        left_gs === gs ? gs_env : complex(left_gs)
    else
        left_gs
    end
    O_env = (need_complex_envs && scalartype(O) <: Real) ? complex(O) : O
    mpo_envs = isnothing(envs) ? MPSKit.environments(left_gs_env, O_env, gs_env) : envs
    qp0 = MPSKit.LeftGaugedQP(zero, left_gs, gs; sector = something(sector, one(sectortype(gs))))
    qp = (need_complex_envs && scalartype(qp0) <: Real) ? zerovector(qp0, complex(TR)) : qp0
    backend = _effective_backend(MPSKit.Defaults.backend(), qp)
    res = _project_mpo_tangent!(qp, O_env, gs_env, left_gs_env, mpo_envs, backend, TR)
    isnothing(res) && return _project_mpo_tangent!(zerovector(qp0, complex(TR)), O_env, gs_env, left_gs_env, mpo_envs, backend, TR)
    return res
end

"""
    project_tangent(op, gs::MPSKit.AbstractFiniteMPS; site = nothing, momentum = nothing, kwargs...) -> (qp, b0, expval)

Project `op|gs⟩` onto the one-site quasiparticle tangent space of the finite MPS `gs` and return the
normalized tangent vector `qp`, its norm `b0` and the ground-state expectation value `expval = ⟨gs|op|gs⟩`
(subtracted from the projection; zero for charged operators).

`op` may be an N-site `AbstractTensorMap`, a [`LocalMPO`](@ref), a vector of such operators (one per site)
or a `FiniteMPO`/`FiniteMPOHamiltonian`. Without `momentum`, a single operator is placed at `site`
(default: the centre of the chain); with `momentum = 2πn/L`, it is summed over all sites with the
plane-wave amplitudes `exp(i k j) / √N`. `pos` and `k` are aliases of `site` and `momentum`.
"""
function project_tangent(
        op, gs::MPSKit.AbstractFiniteMPS;
        pos::Union{Nothing, Int} = nothing,
        site::Union{Nothing, Int} = pos,
        k::Union{Nothing, Real} = nothing,
        momentum::Union{Nothing, Real} = k,
        kwargs...
    )
    isnothing(momentum) && return _project_tangent_sites(op, gs; site, kwargs...)
    return project_tangent(op, gs, momentum; site, kwargs...)
end

project_tangent(op, pos::Int, gs::MPSKit.AbstractFiniteMPS, k::Real; kwargs...) =
    project_tangent(op, gs, k; site = pos, kwargs...)
