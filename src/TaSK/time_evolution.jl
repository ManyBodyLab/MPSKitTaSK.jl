function _promote_qp_complex(phi::MPSKit.QP)
    TS = scalartype(phi)
    TS <: Complex && return phi
    TC = complex(TS)
    phi_c = zerovector(phi, TC)
    for j in eachindex(phi.Xs)
        VectorInterface.scale!(phi_c.Xs[j], _ensure_gpu_eltype(phi.Xs[j], TC), one(TC))
    end
    return phi_c
end

"""
    task_time_evolve(res::TaSKResult, t::Real; scale_by_b0 = false)

Time-evolve the initial tangent vector within the stored Krylov basis: `exp(-i H t) |phi0⟩`.
"""
function task_time_evolve(res::TaSKResult, t::Real; scale_by_b0::Bool = false)
    isempty(res.basis) && throw(ArgumentError("TaSKResult basis was not stored (store_basis = false)"))
    ref = res.basis[1]
    TR = real(scalartype(ref))
    if isempty(res.energies)
        return zerovector(ref, complex(scalartype(ref)))
    end
    m = length(res.basis)
    F = eigen(res.T_kr)
    U = F.vectors
    vals = F.values
    t_eff = _match_dt(t, ref)
    prefactor = scale_by_b0 ? res.b0 : one(TR)
    TC = complex(promote_type(eltype(res.energies), eltype(res.weights), scalartype(ref), typeof(t_eff)))
    c = zeros(TC, m)
    exp_factors = cis.(-vals .* t_eff)
    for j in 1:m
        val_j = zero(TC)
        for i in 1:m
            val_j += U[j, i] * exp_factors[i] * conj(U[1, i])
        end
        c[j] = prefactor * val_j
    end

    phi_t = zerovector(ref, TC)
    for j in 1:m
        if abs(c[j]) > 1.0e-15
            b_j = res.basis[j]
            if scalartype(b_j) !== TC
                t_b = _ref_tensor(b_j)
                if !isnothing(t_b) && !_is_host_array(t_b.data)
                    b_j = _promote_qp_complex(b_j)
                end
            end
            phi_t = add!!(phi_t, b_j, c[j])
        end
    end
    return phi_t
end

function task_time_evolve(
        H, phi0::MPSKit.QP, t::Real, alg::TaSK = TaSK();
        gs_envs = nothing,
        envs = gs_envs,
        lenvs = nothing,
        renvs = nothing,
        scale_by_b0::Bool = true
    )
    lenvs_eff = isnothing(lenvs) ? envs : lenvs
    res = task_lanczos(H, phi0, alg, lenvs_eff, renvs; b0 = 1.0, store_basis = true)
    return task_time_evolve(res, t; scale_by_b0 = scale_by_b0)
end

function MPSKit.timestep(
        phi::MPSKit.QP, H, t, dt, alg::TaSK, envs = nothing;
        gs_envs = nothing,
        lenvs = nothing,
        renvs = nothing
    )
    lenvs_in = !isnothing(lenvs) ? lenvs : (!isnothing(envs) ? envs : gs_envs)
    H_eff, phi_eff, lenvs_eff, renvs_eff = _gpu_uniform_complex(H, phi, lenvs_in, renvs)
    if isnothing(lenvs_eff)
        lenvs_eff = MPSKit.environments(phi_eff.left_gs, H_eff, phi_eff.left_gs)
    end
    if isnothing(renvs_eff)
        renvs_eff = !MPSKit.istopological(phi_eff) ? lenvs_eff : MPSKit.environments(phi_eff.right_gs, H_eff, phi_eff.right_gs)
    end
    phi_next = task_time_evolve(H_eff, phi_eff, dt, alg; lenvs = lenvs_eff, renvs = renvs_eff, scale_by_b0 = true)
    return phi_next, lenvs_eff
end

# NOTE: type piracy (MPSKit function and types); this TDVP step of a quasiparticle state
# serves as the reference for `timestep(…, ::TaSK)` and belongs upstream in MPSKit.
function MPSKit.timestep(
        phi::MPSKit.QP, H, t::Number, dt::Number, alg::MPSKit.TDVP, envs = nothing;
        gs_envs = nothing,
        lenvs = !isnothing(envs) ? envs : (!isnothing(gs_envs) ? gs_envs : nothing),
        renvs = nothing,
        alg_environments = MPSKit.Defaults.alg_environments()
    )
    H, phi_c, lenvs, renvs = _gpu_uniform_complex(H, phi, lenvs, renvs; force_complex = true)
    phi_c = _promote_qp_complex(phi_c)
    if isnothing(lenvs)
        lenvs = MPSKit.environments(phi_c.left_gs, H, phi_c.left_gs)
    end
    if isnothing(renvs)
        renvs = !MPSKit.istopological(phi_c) ? lenvs : MPSKit.environments(phi_c.right_gs, H, phi_c.right_gs)
    end
    E = MPSKit.effective_excitation_renormalization_energy(H, phi_c, lenvs, renvs)
    H_eff = MPSKit.EffectiveExcitationHamiltonian(H, lenvs, renvs, E)
    backend_eff = _effective_backend(alg.backend, phi_c)
    integ_eff = _effective_integrator(alg.integrator, phi_c; storage = H_eff.storage, H = H)
    op = _ExcitationOp(H_eff, alg_environments, backend_eff)
    phi_next, _ = try
        KrylovKit.exponentiate(op, -im * _match_dt(dt, phi_c), phi_c, integ_eff)
    finally
        _release_excitation_op!(H_eff)
    end
    return phi_next, lenvs
end

"""
    tdvp_correlator(H, qp::MPSKit.QP, times; alg = TDVP(), envs = nothing, alg_environments = MPSKit.Defaults.alg_environments()) -> Vector

Real-time correlator `C(t) = ⟨qp| exp(-i H t) |qp⟩` at the increasing `times`, obtained by evolving
`qp` with the TDVP integrator within the quasiparticle tangent space. This is the time-domain reference
for [`evaluate_correlator`](@ref) of a TaSK result (for a normalized `qp`, multiply by `b0^2`).
"""
function tdvp_correlator(
        H, qp::MPSKit.QP, times::AbstractVector{<:Real};
        alg::MPSKit.TDVP = MPSKit.TDVP(),
        gs_envs = nothing,
        envs = gs_envs,
        lenvs = nothing,
        renvs = nothing,
        alg_environments = MPSKit.Defaults.alg_environments()
    )
    H, qp_c, lenvs, renvs = _gpu_uniform_complex(H, qp, isnothing(lenvs) ? envs : lenvs, renvs; force_complex = true)
    qp_c = _promote_qp_complex(qp_c)
    if isnothing(lenvs)
        lenvs = MPSKit.environments(qp_c.left_gs, H, qp_c.left_gs)
    end
    if isnothing(renvs)
        renvs = !MPSKit.istopological(qp_c) ? lenvs : MPSKit.environments(qp_c.right_gs, H, qp_c.right_gs)
    end
    E = MPSKit.effective_excitation_renormalization_energy(H, qp_c, lenvs, renvs)
    H_eff = MPSKit.EffectiveExcitationHamiltonian(H, lenvs, renvs, E)
    backend_eff = _effective_backend(alg.backend, qp_c)
    integ_eff = _effective_integrator(alg.integrator, qp_c; storage = H_eff.storage, H = H)
    f = _ExcitationOp(H_eff, alg_environments, backend_eff)

    C = Vector{complex(scalartype(qp_c))}(undef, length(times))
    ϕ = copy(qp_c)
    t_prev = zero(eltype(times))
    try
        for (i, t) in enumerate(times)
            if t != t_prev
                ϕ, = KrylovKit.exponentiate(f, -im * _match_dt(t - t_prev, qp_c), ϕ, integ_eff)
            end
            C[i] = dot(qp_c, ϕ)
            t_prev = t
        end
    finally
        _release_excitation_op!(H_eff)
    end
    return C
end

"""
    tdvp_structure_factor(H, O, gs, k_grid, ω_grid; σ = 0.05, dt = 0.1, tmax = 5 / σ, alg = TDVP(), envs = nothing, kwargs...)

Momentum-resolved dynamical structure factor from TDVP time evolution of the projected states
`O_k|gs⟩` within the tangent space, Fourier transformed with a Gaussian window of width `σ`
(see [`correlator_spectrum`](@ref)). This is directly comparable to the Gaussian broadening of the
TaSK poles from [`dynamical_structure_factor`](@ref). Remaining keyword arguments are passed to
[`project_tangent`](@ref). Returns a named tuple with `k_grid`, `k_over_pi`, `omega_grid`, `times`,
`S_kw` (`ω × k`) and the `correlators` `C_k(t)`.
"""
function tdvp_structure_factor(
        H, O, gs::MPSKit.AbstractMPS, k_grid::AbstractVector{<:Real}, ω_grid::AbstractVector{<:Real};
        σ::Real = 0.05, dt::Real = 0.1, tmax::Real = 5 / σ,
        alg::MPSKit.TDVP = MPSKit.TDVP(),
        gs_envs = nothing,
        envs = gs_envs,
        kwargs...
    )
    lenvs = isnothing(envs) ? MPSKit.environments(gs, H, gs) : envs
    TR = promote_type(real(scalartype(gs)), eltype(k_grid), eltype(ω_grid))
    times = collect(TR, range(0, tmax; step = dt))
    S_kw = zeros(TR, length(ω_grid), length(k_grid))
    correlators = Vector{Vector{complex(TR)}}(undef, length(k_grid))
    for (j, k) in enumerate(k_grid)
        qp, b0, = project_tangent(O, gs, k; kwargs...)
        C = if b0 > sqrt(eps(TR))
            renvs = !MPSKit.istopological(qp) ? lenvs : MPSKit.environments(qp.right_gs, H, qp.right_gs)
            b0^2 .* tdvp_correlator(H, qp, times; alg, lenvs, renvs)
        else
            zeros(complex(TR), length(times))
        end
        correlators[j] = C
        S_kw[:, j] .= correlator_spectrum(times, C, ω_grid; σ)
    end
    return (
        k_grid = collect(TR, k_grid),
        k_over_pi = collect(TR, k_grid) ./ TR(π),
        omega_grid = collect(TR, ω_grid),
        times = times,
        S_kw = S_kw,
        correlators = correlators,
    )
end
