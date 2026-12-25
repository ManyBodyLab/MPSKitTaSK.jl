"""
    TaSK(; krylovdim = 30, tol = MPSKit.Defaults.tol, verbosity = MPSKit.Defaults.verbosity, orth = KrylovKit.ModifiedGramSchmidt2(), basis = KrylovKit.KrylovDefaults.basis, kwargs...)

Tangent-space Krylov (TaSK) algorithm: a Lanczos recursion of the excitation Hamiltonian
within the quasiparticle tangent space of a ground state (arXiv:2510.07279).

`basis` selects the [`KrylovKit.AbstractBasisSpec`](@ref) passed to `KrylovKit.LanczosIterator`
(default: `KrylovKit.OrthonormalBasisSpec()`). When `basis` is left at the default and
`MPSKit.Defaults.krylov_basis_storage()` is opted in, the storage of `H_eff` (`DiskStorage` →
`MmapBasisSpec`, `HostEnvStorage` → `HostStagedBasisSpec`) is mapped automatically.
Non-default `QP` basis allocation (`StridedBasisSpec`, `MmapBasisSpec`, `HostStagedBasisSpec`)
requires the AFeuerpfeil `MPSKit` fork at or after the `QP` flat-storage commit.

`verbosity` follows the MPSKit levels (`0`: none, `1`: warnings, `2`: start/finish,
`3`: every Lanczos step), reporting the lowest Ritz value (`obj`, the lowest excitation energy resolved so far)
and its residual norm (`err`).
"""
@kwdef struct TaSK{O, E, B, F, BS <: KrylovKit.AbstractBasisSpec} <: MPSKit.Algorithm
    krylovdim::Int = 30
    tol::Float64 = MPSKit.Defaults.tol
    verbosity::Int = MPSKit.Defaults.verbosity
    orth::O = KrylovKit.ModifiedGramSchmidt2()
    alg_environments::E = MPSKit.Defaults.alg_environments(; dynamic_tols = false)
    backend::B = MPSKit.Defaults.backend()
    finalize::F = MPSKit.Defaults._finalize
    basis::BS = KrylovKit.KrylovDefaults.basis
end

function TaSK(
        krylovdim::Int, tol::Float64, verbosity::Int, orth::O,
        alg_environments::E, backend::B, finalize::F
    ) where {O, E, B, F}
    return TaSK(
        krylovdim, tol, verbosity, orth, alg_environments, backend, finalize,
        KrylovKit.KrylovDefaults.basis,
    )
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
`offload_basis = true` (without `disk_basis`, `basis_dir`, `checkpoint_dir`, or `on_step`)
delegates directly to the standard `KrylovKit.LanczosIterator` path without extra copies.

## Disk-backed basis, callbacks, and resumable checkpoints
- `disk_basis::Bool = false`, `basis_dir::Union{Nothing, AbstractString} = nothing`: requires
  `offload_basis = true` (passing `disk_basis = true` or `basis_dir !== nothing` with
  `offload_basis = false` throws `ArgumentError`). Offloaded basis vectors `v_0001.bin`,
  `v_0002.bin`, … are written atomically to a local POSIX filesystem (not gcsfuse) and streamed
  back through a single pre-allocated host buffer. Pass `store_basis = false` for `O(1)` host
  RAM; otherwise `store_basis = true` materializes all `k` basis vectors onto host RAM at return.
  When `basis_dir === nothing`, a temporary directory is created and removed in `finally`; when
  `basis_dir !== nothing`, it is preserved on exit.
- `on_step = nothing`: invoked after every Krylov step `k = 1..m` with a `NamedTuple`
  `(; k, krylovdim, alpha, beta, alphas, betas, w1, basis_dir, v_file, v_dev, w_dev, converged,
  total_b0, expval, orth, v_promoted, checkpoint_key)`, where `alphas` and `betas` are fresh
  step-`k` snapshots safe to retain across steps, `w_dev` is the unnormalized residual
  (`‖w_dev‖ == beta`), and `v_dev` / `w_dev` are ephemeral device views valid only during the
  callback invocation (freed on the next step). `v_file` is the path to `v_000k.bin` only when
  all basis vectors are written to disk (`keep_all_host`), and `nothing` otherwise.
- `checkpoint_dir::Union{Nothing, AbstractString} = nothing`,
  `checkpoint_every::Union{Nothing, Int} = nothing`, `checkpoint_key::UInt64 = UInt64(0)`,
  `on_checkpoint = nothing`: enables disk-backed offloaded execution in `checkpoint_dir` (even
  if `offload_basis` is left at its default `false`; local POSIX filesystem only, not gcsfuse)
  and auto-resumes if `lanczos_state.bin` plus `v_0001.bin..v_k.bin` and `w_XXXX.bin` (matching
  step `k`) exist and match `(checkpoint_key, eltype, n_sites, site_lengths, b0, expval, orth,
  v_0001 ≈ phi0)` (mismatches throw `ArgumentError`). When `checkpoint_every === nothing`, defaults
  to `1` if `checkpoint_dir !== nothing` and `0` otherwise; pass `checkpoint_every = 0` explicitly
  to disable automatic checkpointing (e.g., for manual [`save_lanczos_checkpoint`](@ref) inside
  `on_step`). When active, atomically writes `w_XXXX.bin`, then `lanczos_state.bin`, prunes older
  `w_*.bin` files, and invokes `on_checkpoint` with fresh `alphas`/`betas` snapshots.
- `gs_energy = nothing`: optional precomputed excitation renormalization energy (matching
  `MPSKit.effective_excitation_renormalization_energy`). When provided, skips recomputing `E`.
- `qp_storage = nothing`: optional environment storage backend forwarded to
  `MPSKit.EffectiveExcitationHamiltonian(...; storage = qp_storage)`.

## Orthogonalizer staging note (3-QP peak VRAM cap)
On the offloaded path, `ModifiedGramSchmidt2()` (default) requires 1 staging pass over
`V[1..k-1]` per reorthogonalization step, while `ClassicalGramSchmidt*` variants intentionally
perform 2 staging passes (inner products, then axpy updates) so that peak device memory remains
capped at 3 quasiparticle vectors (`v`, `w`, and a single reusable staging buffer `q_dev`).
"""
function task_lanczos(
        H, phi0::MPSKit.QP, alg::TaSK = TaSK(),
        lenvs = nothing,
        renvs = nothing;
        gs_envs = nothing,
        envs = gs_envs,
        b0::Real = 1.0,
        expval::Number = 0.0,
        gs_energy = nothing,
        qp_storage = nothing,
        store_basis::Bool = true,
        offload_basis::Bool = false,
        reuse_phi0::Bool = false,
        disk_basis::Bool = false,
        basis_dir::Union{Nothing, AbstractString} = nothing,
        on_step = nothing,
        checkpoint_dir::Union{Nothing, AbstractString} = nothing,
        checkpoint_every::Union{Nothing, Int} = nothing,
        checkpoint_key::UInt64 = UInt64(0),
        on_checkpoint = nothing,
    )
    if (disk_basis || !isnothing(basis_dir)) && !offload_basis
        throw(ArgumentError("disk_basis=true or basis_dir requires offload_basis=true"))
    end
    eff_ckpt_every = isnothing(checkpoint_every) ? (isnothing(checkpoint_dir) ? 0 : 1) : checkpoint_every
    eff_ckpt_every >= 0 || throw(ArgumentError("checkpoint_every must be >= 0, got $eff_ckpt_every"))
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

    E = isnothing(gs_energy) ?
        MPSKit.effective_excitation_renormalization_energy(H, phi_norm, lenvs, renvs) :
        gs_energy
    H_eff = _build_effective_excitation_hamiltonian(H, lenvs, renvs, E, qp_storage)
    backend_eff = _effective_backend(alg.backend, phi_norm)
    op = _ExcitationOp(H_eff, alg.alg_environments, backend_eff)
    tol_eff = TR === Float64 ? alg.tol : max(alg.tol, Float64(eps(TR)^(3 / 4)))

    use_disk_or_ckpt = !isnothing(checkpoint_dir) || disk_basis || !isnothing(basis_dir)
    use_offloaded = (offload_basis && !_is_host_qp(phi_norm)) ||
        use_disk_or_ckpt ||
        !isnothing(on_step)

    if use_offloaded
        return try
            _task_lanczos_offloaded(
                op, phi_norm, alg, tol_eff, total_b0, TC(expval), store_basis;
                disk_basis = disk_basis,
                basis_dir = basis_dir,
                on_step = on_step,
                checkpoint_dir = checkpoint_dir,
                checkpoint_every = eff_ckpt_every,
                checkpoint_key = checkpoint_key,
                on_checkpoint = on_checkpoint,
            )
        finally
            _release_excitation_op!(H_eff)
        end
    end

    basis_eff = _effective_task_basis(alg.basis, H_eff.storage, phi_norm, H)
    iter = KrylovKit.LanczosIterator(
        op, phi_norm, alg.orth; basis = basis_eff, maxdim = alg.krylovdim
    )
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
# for `V_host[1..k-1]` (and a single reusable host read buffer `host_buf` when disk-backed)
# plus the already-resident device vector `v = V[k]`.
# Note: when `q_dev` already holds `V_host[k-1]` from `_lanczos_three_term!`, for `k == 2` we
# reuse `q_dev` directly without re-staging; for `k >= 3` we stage `V_host[1..k-1]` in order.
function _reorth_pass!(::_MGSStyle, w, V_host, host_buf, q_dev, v, k::Int, s_buf)
    if k == 2
        sp = inner(q_dev, w)
        w = add!!(w, q_dev, -sp)
    else
        @inbounds for j in 1:(k - 1)
            _basis_stage_to_qp!(q_dev, V_host, host_buf, j)
            s = inner(q_dev, w)
            w = add!!(w, q_dev, -s)
        end
    end
    sv = inner(v, w)
    w = add!!(w, v, -sv)
    return w, sv
end

# CGS performs 2 staging passes over V[1..k-1] (inner products, then axpy updates) intentionally
# instead of adding a 4th GPU QP buffer, preserving the 3-QP peak VRAM cap (v, w, q_dev).
function _reorth_pass!(::_CGSStyle, w, V_host, host_buf, q_dev, v, k::Int, s_buf::Vector)
    resize!(s_buf, k)
    if k == 2
        @inbounds s_buf[1] = inner(q_dev, w)
        @inbounds s_buf[2] = inner(v, w)
        @inbounds w = add!!(w, q_dev, -s_buf[1])
        @inbounds w = add!!(w, v, -s_buf[2])
        return w, @inbounds(s_buf[2])
    end
    @inbounds for j in 1:(k - 1)
        _basis_stage_to_qp!(q_dev, V_host, host_buf, j)
        s_buf[j] = inner(q_dev, w)
    end
    @inbounds s_buf[k] = inner(v, w)
    @inbounds for j in 1:(k - 1)
        _basis_stage_to_qp!(q_dev, V_host, host_buf, j)
        w = add!!(w, q_dev, -s_buf[j])
    end
    @inbounds w = add!!(w, v, -s_buf[k])
    return w, @inbounds(s_buf[k])
end

@inline function _reorth_one!(::Val{:init}, style, w, V_host, host_buf, q_dev, v, k::Int, s_buf)
    dα = inner(v, w)
    return add!!(w, v, -dα), dα
end
@inline function _reorth_one!(::Val{:expand}, style, w, V_host, host_buf, q_dev, v, k::Int, s_buf)
    return _reorth_pass!(style, w, V_host, host_buf, q_dev, v, k, s_buf)
end

# Shared reorthogonalization + final residual-norm driver for step 1 (`Val(:init)`) and step
# `k >= 2` (`Val(:expand)`). Evaluates `_qp_norm(w)` only where required: once after projection
# for single-pass CGS/MGS, once after the mandatory second pass for CGS2/MGS2 (never pre-pass),
# and pre/post as needed by the iterative reorthogonalization criterion for CGSIR/MGSIR.
function _reorthogonalize_offloaded!(
        mode, style, ::Union{KrylovKit.ClassicalGramSchmidt, KrylovKit.ModifiedGramSchmidt},
        w, α, βold_ref, V_host, host_buf, q_dev, v, k::Int, s_buf
    )
    TR = real(scalartype(v))
    β = TR(_qp_norm(w))
    return w, α, β
end

function _reorthogonalize_offloaded!(
        mode, style, ::Union{KrylovKit.ClassicalGramSchmidt2, KrylovKit.ModifiedGramSchmidt2},
        w, α, βold_ref, V_host, host_buf, q_dev, v, k::Int, s_buf
    )
    TR = real(scalartype(v))
    w, dα = _reorth_one!(mode, style, w, V_host, host_buf, q_dev, v, k, s_buf)
    α += dα
    β = TR(_qp_norm(w))
    return w, α, β
end

function _reorthogonalize_offloaded!(
        mode, style, orth::Union{KrylovKit.ClassicalGramSchmidtIR, KrylovKit.ModifiedGramSchmidtIR},
        w, α, βold_ref, V_host, host_buf, q_dev, v, k::Int, s_buf
    )
    TR = real(scalartype(v))
    β = TR(_qp_norm(w))
    nold = mode === Val(:init) ? βold_ref : sqrt(abs2(β) + abs2(α) + abs2(βold_ref))
    while eps(one(β)) < β < orth.η * nold
        nold = β
        w, dα = _reorth_one!(mode, style, w, V_host, host_buf, q_dev, v, k, s_buf)
        α += dα
        β = TR(_qp_norm(w))
    end
    return w, α, β
end

function _lanczos_step_offloaded!(
        style, orth, w, v_prev, v, βold, V_host, host_buf, q_dev, k::Int, s_buf
    )
    w, α = _lanczos_three_term!(style, w, v_prev, v, βold)
    return _reorthogonalize_offloaded!(
        Val(:expand), style, orth, w, α, βold, V_host, host_buf, q_dev, v, k, s_buf
    )
end

@inline _fire_on_step!(
        ::Nothing, αs, βs, β, krylovdim::Int, eff_basis_dir, V_host, keep_all_host::Bool,
        v, w, tol_eff::Float64, total_b0, expval, orth, v_promoted::Bool, checkpoint_key::UInt64
    ) = nothing
function _fire_on_step!(
        on_step, αs, βs, β, krylovdim::Int, eff_basis_dir, V_host, keep_all_host::Bool,
        v, w, tol_eff::Float64, total_b0, expval, orth, v_promoted::Bool, checkpoint_key::UInt64
    )
    k = length(αs)
    _, w1 = _lowest_ritz_tridiag(αs, βs)
    on_step((;
        k = k,
        krylovdim = krylovdim,
        alpha = αs[end],
        beta = β,
        alphas = copy(αs),
        betas = copy(βs),
        w1 = w1,
        basis_dir = eff_basis_dir,
        v_file = keep_all_host ? _basis_vec_file(V_host, k) : nothing,
        v_dev = v,
        w_dev = w,
        converged = (β < tol_eff || k >= krylovdim),
        total_b0 = total_b0,
        expval = expval,
        orth = orth,
        v_promoted = v_promoted,
        checkpoint_key = checkpoint_key,
    ))
    return nothing
end

@inline _fire_on_checkpoint!(
        ::Nothing, k::Int, krylovdim::Int, ckpt_dir::String,
        new_v_files::Vector{String}, w_file::String, state_file::String,
        αs, βs, β
    ) = nothing
function _fire_on_checkpoint!(
        on_checkpoint, k::Int, krylovdim::Int, ckpt_dir::String,
        new_v_files::Vector{String}, w_file::String, state_file::String,
        αs, βs, β
    )
    _, w1 = _lowest_ritz_tridiag(αs, βs)
    on_checkpoint((;
        k = k,
        krylovdim = krylovdim,
        checkpoint_dir = ckpt_dir,
        new_v_files = new_v_files,
        w_file = w_file,
        state_file = state_file,
        alphas = copy(αs),
        betas = copy(βs),
        beta = β,
        w1 = w1,
    ))
    return nothing
end

@inline function _maybe_save_checkpoint!(
        ckpt_dir::Nothing, checkpoint_every::Int, checkpoint_key::UInt64, on_checkpoint,
        last_ckpt_k::Int, host_buf, w, site_lengths, v_promoted::Bool,
        orth, β, total_b0, expval, αs, βs, krylovdim::Int, force::Bool
    )
    return last_ckpt_k
end

function _maybe_save_checkpoint!(
        ckpt_dir::String, checkpoint_every::Int, checkpoint_key::UInt64, on_checkpoint,
        last_ckpt_k::Int, host_buf::Vector{Vector{TS}}, w::MPSKit.QP,
        site_lengths::Vector{Int}, v_promoted::Bool, orth,
        β::TR, total_b0::TR, expval::TC, αs::Vector{TR}, βs::Vector{TR},
        krylovdim::Int, force::Bool
    ) where {TS, TR <: Real, TC <: Complex}
    k = length(αs)
    should_save = (checkpoint_every > 0 && k > last_ckpt_k && (k % checkpoint_every == 0 || force))
    should_save || return last_ckpt_k
    w_file, state_file = _save_step_checkpoint!(
        ckpt_dir, host_buf, w, site_lengths, v_promoted, orth, checkpoint_key,
        β, total_b0, expval, αs, βs
    )
    new_v_files = String[_basis_vec_path(ckpt_dir, j) for j in (last_ckpt_k + 1):k]
    _fire_on_checkpoint!(on_checkpoint, k, krylovdim, ckpt_dir, new_v_files, w_file, state_file, αs, βs, β)
    return k
end

@inline function _stage_prev_vector!(q_dev, V_host, host_buf, v_prev_host, k::Int, keep_all_host::Bool)
    if keep_all_host
        return _basis_stage_to_qp!(q_dev, V_host, host_buf, k - 1)
    end
    return _stage_host_to_qp!(q_dev, v_prev_host)
end

@inline function _capture_prev_vector!(v_prev_host::Vector{Vector{TS}}, v::MPSKit.QP, ::Bool) where {TS}
    return _offload_xs_into_host!(v_prev_host, v)
end
@inline function _capture_prev_vector!(::Nothing, v::MPSKit.QP, keep_all_host::Bool)
    return keep_all_host ? nothing : _offload_xs_to_host(v)
end

# Dedicated loop body so `with_verbosity` closure captures only immutable bindings (zero `Core.Box`).
# Peak-VRAM invariant: before every `op(v)` call, all previous Krylov vectors and staging buffers
# are explicitly freed on device (`_free_qp_xs!`) and their host copy lives in `V_host` / `v_prev_host`.
# Thus during `op(v)` ONLY `v` and the output `w = op(v)` occupy device memory (2 QPs instead of 4-6).
function _run_lanczos_offloaded_loop!(
        op, v::Q, w::Q, β::TR, αs::Vector{TR}, βs::Vector{TR},
        V_host, host_buf, v_prev_host, s_buf, alg::TaSK, tol_eff::Float64,
        style, keep_all_host::Bool,
        eff_basis_dir, on_step, ckpt_dir, checkpoint_every::Int, checkpoint_key::UInt64, on_checkpoint,
        last_ckpt_k::Int, site_lengths::Vector{Int}, v_promoted::Bool,
        total_b0::TR, expval::TC
    ) where {Q <: MPSKit.QP, TR <: Real, TC <: Complex}
    orth = alg.orth
    log = IterLog("TaSK")
    @log_initialization loginit!(log, _lowest_ritz_tridiag(αs, βs)...)
    while length(αs) < alg.krylovdim && β >= tol_eff
        βold = β
        rmul!(w, inv(βold))
        # Release the previous basis vector `v` from device BEFORE calling `op(w)`:
        # its host copy is already in `V_host[end]` (when `keep_all_host`) or `v_prev_host`.
        if !keep_all_host
            v_prev_host = _capture_prev_vector!(v_prev_host, v, keep_all_host)
        end
        _free_qp_xs!(v)
        v = w
        k = length(αs) + 1
        if keep_all_host
            _basis_push_from_qp!(V_host, host_buf, v)
        end
        w = op(v)
        # Allocate a single transient device staging buffer after `op(v)` has released its
        # sweep scratch, stage `V[k-1]` (and `V[1..k-2]` during reorth), then free it immediately
        # so the next `op(v)` starts with zero stale QP buffers on the device.
        q_dev = similar(v)
        _stage_prev_vector!(q_dev, V_host, host_buf, v_prev_host, k, keep_all_host)
        w, α_k, β = _lanczos_step_offloaded!(style, orth, w, q_dev, v, βold, V_host, host_buf, q_dev, k, s_buf)
        _free_qp_xs!(q_dev)
        _check_hermitian(α_k, βold, β)
        push!(αs, TR(real(α_k)))
        push!(βs, β)
        @log_iteration logiter!(log, length(αs), _lowest_ritz_tridiag(αs, βs)...)
        _fire_on_step!(
            on_step, αs, βs, β, alg.krylovdim, eff_basis_dir, V_host, keep_all_host,
            v, w, tol_eff, total_b0, expval, orth, v_promoted, checkpoint_key
        )
        is_final = (β < tol_eff || length(αs) >= alg.krylovdim)
        last_ckpt_k = _maybe_save_checkpoint!(
            ckpt_dir, checkpoint_every, checkpoint_key, on_checkpoint, last_ckpt_k, host_buf, w,
            site_lengths, v_promoted, orth, β, total_b0, expval, αs, βs, alg.krylovdim, is_final
        )
    end
    @log_convergence logfinish!(log, length(αs), _lowest_ritz_tridiag(αs, βs)...)
    _free_qp_xs!(w)
    return v
end

function _finish_offloaded_result(
        v_final::MPSKit.QP, αs::Vector{TR}, βs::Vector{TR}, V_host, host_buf,
        total_b0::TR, expval::TC, store_basis::Bool;
        v_is_v1::Bool = (length(αs) == 1),
    ) where {TR <: Real, TC <: Complex}
    if length(βs) == length(αs)
        pop!(βs)
    end
    T_kr = SymTridiagonal(αs, βs)
    F = eigen(T_kr)
    energies = F.values
    weights = (total_b0^2) .* abs2.(F.vectors[1, :])

    if store_basis
        host_tpl = _to_host_template(v_final)
        _free_qp_xs!(v_final)
        basis_host = _materialize_basis_host(host_tpl, V_host)
        return TaSKResult(energies, weights, T_kr, total_b0, expval, basis_host[1], basis_host)
    else
        # Reuse `v_final`'s device buffers to return normalized phi0 on device without extra VRAM.
        phi1_dev = v_is_v1 ? v_final : _basis_stage_to_qp!(v_final, V_host, host_buf, 1)
        return TaSKResult(energies, weights, T_kr, total_b0, expval, phi1_dev, typeof(phi1_dev)[])
    end
end

function _task_lanczos_offloaded_core(
        op, v::Q, w::Q, β::TR, αs::Vector{TR}, βs::Vector{TR},
        V_host, host_buf, v_prev_host, alg::TaSK, tol_eff::Float64,
        style, keep_all_host::Bool, total_b0::TR, expval::TC, store_basis::Bool,
        eff_basis_dir, on_step, ckpt_dir, checkpoint_every::Int, checkpoint_key::UInt64,
        on_checkpoint, last_ckpt_k::Int, site_lengths::Vector{Int}, v_promoted::Bool,
        resumed::Bool
    ) where {Q <: MPSKit.QP, TR <: Real, TC <: Complex}
    TS = scalartype(v)
    s_buf = TS[]
    orth = alg.orth

    if !resumed
        _fire_on_step!(
            on_step, αs, βs, β, alg.krylovdim, eff_basis_dir, V_host, keep_all_host,
            v, w, tol_eff, total_b0, expval, orth, v_promoted, checkpoint_key
        )
        is_final = (β < tol_eff || length(αs) >= alg.krylovdim)
        last_ckpt_k = _maybe_save_checkpoint!(
            ckpt_dir, checkpoint_every, checkpoint_key, on_checkpoint, last_ckpt_k, host_buf, w,
            site_lengths, v_promoted, orth, β, total_b0, expval, αs, βs, alg.krylovdim, is_final
        )
    end

    v_final = let op = op, v = v, w = w, β = β, αs = αs, βs = βs,
            V_host = V_host, host_buf = host_buf, v_prev_host = v_prev_host, s_buf = s_buf,
            alg = alg, tol_eff = tol_eff, style = style, keep_all_host = keep_all_host,
            eff_basis_dir = eff_basis_dir, on_step = on_step, ckpt_dir = ckpt_dir,
            checkpoint_every = checkpoint_every, checkpoint_key = checkpoint_key,
            on_checkpoint = on_checkpoint, last_ckpt_k = last_ckpt_k,
            site_lengths = site_lengths, v_promoted = v_promoted,
            total_b0 = total_b0, expval = expval
        with_verbosity(; alg.verbosity) do
            _run_lanczos_offloaded_loop!(
                op, v, w, β, αs, βs, V_host, host_buf, v_prev_host, s_buf, alg, tol_eff,
                style, keep_all_host, eff_basis_dir, on_step, ckpt_dir, checkpoint_every,
                checkpoint_key, on_checkpoint, last_ckpt_k, site_lengths, v_promoted,
                total_b0, expval
            )
        end
    end

    return _finish_offloaded_result(v_final, αs, βs, V_host, host_buf, total_b0, expval, store_basis)
end

function _task_lanczos_offloaded_resume(
        op, phi_norm::MPSKit.QP, ckpt, alg::TaSK, tol_eff::Float64,
        style, keep_all_host::Bool, total_b0::Real, expval::Number, store_basis::Bool,
        eff_basis_dir::String, on_step, ckpt_dir::String, checkpoint_every::Int,
        checkpoint_key::UInt64, on_checkpoint
    )
    TS = ckpt.eltype
    TR = real(TS)
    TC = complex(TR)
    v = ckpt.v_promoted ? _promote_qp_to_complex(phi_norm, TS) : phi_norm
    if ckpt.v_promoted
        _free_qp_xs!(phi_norm)
    end
    site_lengths = ckpt.site_lengths
    store = _DiskBasisStore{TS}(eff_basis_dir, site_lengths; n_vecs = ckpt.k)
    host_buf = _alloc_host_xs_buf(v)

    αs = copy(ckpt.alphas)
    βs = copy(ckpt.betas)
    sizehint!(αs, max(length(αs), alg.krylovdim))
    sizehint!(βs, max(length(βs), alg.krylovdim))
    β = ckpt.beta

    # Already reached target krylovdim or breakdown tolerance: skip Lanczos loop and zero extra op(v) calls.
    # Pass `v_is_v1 = false` so `!store_basis` always stages `V[1]` from `v_0001.bin` (even on truncated
    # resume with `ckpt.k > alg.krylovdim == 1`).
    if length(αs) >= alg.krylovdim || β < tol_eff
        if length(αs) > alg.krylovdim
            resize!(αs, alg.krylovdim)
            resize!(βs, alg.krylovdim)
            store = _DiskBasisStore{TS}(eff_basis_dir, site_lengths; n_vecs = alg.krylovdim)
        end
        return _finish_offloaded_result(
            v, αs, βs, store, host_buf, TR(total_b0), TC(expval), store_basis;
            v_is_v1 = false,
        )
    end

    _basis_stage_to_qp!(v, store, host_buf, ckpt.k)
    w = similar(v)
    _read_vec_file_into!(host_buf, ckpt.w_file, ckpt.k)
    _stage_host_to_qp!(w, host_buf)
    v_prev_host = keep_all_host ? nothing : _alloc_host_xs_buf(v)

    return _task_lanczos_offloaded_core(
        op, v, w, β, αs, βs, store, host_buf, v_prev_host, alg, tol_eff,
        style, keep_all_host, TR(total_b0), TC(expval), store_basis,
        eff_basis_dir, on_step, ckpt_dir, checkpoint_every, checkpoint_key,
        on_checkpoint, ckpt.k, site_lengths, ckpt.v_promoted, true
    )
end

function _task_lanczos_offloaded_start(
        op, phi_norm::MPSKit.QP, alg::TaSK, tol_eff::Float64,
        style, keep_all_host::Bool, total_b0::Real, expval::Number, store_basis::Bool,
        use_disk::Bool, eff_basis_dir, on_step, ckpt_dir, checkpoint_every::Int,
        checkpoint_key::UInt64, on_checkpoint
    )
    orth = alg.orth
    # Step 1: mirrors KrylovKit.initialize(LanczosIterator(...)) while holding only (v, w) on device.
    β₀ = real(scalartype(phi_norm))(_qp_norm(phi_norm))
    w = op(phi_norm)
    v_promoted = typeof(w) !== typeof(phi_norm)
    v = if !v_promoted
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
        Val(:init), style, orth, w, α, βold_init, nothing, nothing, nothing, v, 1, s_buf
    )
    _check_hermitian(α, zero(β), β)

    αs = TR[TR(real(α))]
    βs = TR[β]
    sizehint!(αs, alg.krylovdim)
    sizehint!(βs, alg.krylovdim)

    site_lengths = _qp_site_lengths(v)
    if use_disk
        dir_str = eff_basis_dir::String
        store = _DiskBasisStore{TS}(dir_str, site_lengths)
        host_buf = _alloc_host_xs_buf(v)
        _basis_push_from_qp!(store, host_buf, v)
        v_prev_host = keep_all_host ? nothing : _alloc_host_xs_buf(v)
        return _task_lanczos_offloaded_core(
            op, v, w, β, αs, βs, store, host_buf, v_prev_host, alg, tol_eff,
            style, keep_all_host, TR(total_b0), TC(expval), store_basis,
            dir_str, on_step, ckpt_dir, checkpoint_every, checkpoint_key,
            on_checkpoint, 0, site_lengths, v_promoted, false
        )
    else
        V_host = Vector{Vector{Vector{TS}}}()
        sizehint!(V_host, keep_all_host ? alg.krylovdim : 1)
        push!(V_host, _offload_xs_to_host(v))
        v_prev_host = keep_all_host ? nothing : _alloc_host_xs_buf(v)
        return _task_lanczos_offloaded_core(
            op, v, w, β, αs, βs, V_host, nothing, v_prev_host, alg, tol_eff,
            style, keep_all_host, TR(total_b0), TC(expval), store_basis,
            nothing, on_step, nothing, 0, checkpoint_key,
            nothing, 0, site_lengths, v_promoted, false
        )
    end
end

function _task_lanczos_offloaded(
        op, phi_norm::MPSKit.QP, alg::TaSK, tol_eff::Float64,
        total_b0::Real, expval::Number, store_basis::Bool;
        disk_basis::Bool = false,
        basis_dir::Union{Nothing, AbstractString} = nothing,
        on_step = nothing,
        checkpoint_dir::Union{Nothing, AbstractString} = nothing,
        checkpoint_every::Union{Nothing, Int} = nothing,
        checkpoint_key::UInt64 = UInt64(0),
        on_checkpoint = nothing,
    )
    eff_ckpt_every = isnothing(checkpoint_every) ? (isnothing(checkpoint_dir) ? 0 : 1) : checkpoint_every
    eff_ckpt_every >= 0 || throw(ArgumentError("checkpoint_every must be >= 0, got $eff_ckpt_every"))
    orth = alg.orth
    style = _orth_style(orth)
    _orth_tag(orth)

    ckpt_dir = isnothing(checkpoint_dir) ? nothing : String(checkpoint_dir)
    if !isnothing(ckpt_dir) && !isnothing(basis_dir) && abspath(ckpt_dir) != abspath(String(basis_dir))
        throw(ArgumentError("checkpoint_dir ($ckpt_dir) and basis_dir ($basis_dir) conflict; omit basis_dir when setting checkpoint_dir"))
    end
    use_disk = !isnothing(ckpt_dir) || disk_basis || !isnothing(basis_dir)
    own_temp_dir = use_disk && isnothing(ckpt_dir) && isnothing(basis_dir)
    eff_basis_dir = if !isnothing(ckpt_dir)
        _check_local_posix_dir(ckpt_dir, "checkpoint_dir")
        mkpath(ckpt_dir)
        ckpt_dir
    elseif !isnothing(basis_dir)
        d = String(basis_dir)
        _check_local_posix_dir(d, "basis_dir")
        mkpath(d)
        d
    elseif own_temp_dir
        _make_basis_tempdir()
    else
        nothing
    end

    need_reorth = orth isa KrylovKit.Reorthogonalizer
    keep_all_host = need_reorth || store_basis || !isnothing(ckpt_dir)

    return try
        if !isnothing(ckpt_dir) && isfile(_ckpt_state_path(ckpt_dir))
            ckpt = load_lanczos_checkpoint(ckpt_dir; validate_vectors = true)
            _validate_checkpoint_compat(ckpt, phi_norm, orth, total_b0, expval, checkpoint_key)
            return _task_lanczos_offloaded_resume(
                op, phi_norm, ckpt, alg, tol_eff, style, keep_all_host,
                total_b0, expval, store_basis, eff_basis_dir::String, on_step,
                ckpt_dir, eff_ckpt_every, checkpoint_key, on_checkpoint
            )
        end
        return _task_lanczos_offloaded_start(
            op, phi_norm, alg, tol_eff, style, keep_all_host,
            total_b0, expval, store_basis, use_disk, eff_basis_dir, on_step,
            ckpt_dir, eff_ckpt_every, checkpoint_key, on_checkpoint
        )
    finally
        if own_temp_dir && !isnothing(eff_basis_dir)
            rm(eff_basis_dir; force = true, recursive = true)
        end
    end
end
