# Compatibility and device-adaptation helpers for GPU execution and optional
# optimizations from forked MPSKit.jl, while remaining 100% compatible with
# public upstream MPSKit.jl (0.14+).

# Extract a representative `AbstractTensorMap` without mutating MPS gauge state.
_ref_tensor(x::AbstractTensorMap) = x
function _ref_tensor(x::MPSKit.QP)
    !isempty(x.Xs) && return first(x.Xs)
    return _ref_tensor(x.left_gs)
end
function _ref_tensor(x::MPSKit.FiniteMPS)
    for vec in (getfield(x, :ALs), getfield(x, :ACs), getfield(x, :ARs))
        for t in vec
            t isa AbstractTensorMap && return t
        end
    end
    for t in getfield(x, :Cs)
        t isa AbstractTensorMap && return t
    end
    return nothing
end
function _ref_tensor(x::MPSKit.AbstractMPS)
    for prop in (:AL, :AC, :C)
        if hasproperty(x, prop)
            arr = getproperty(x, prop)
            if !isempty(arr)
                t = first(arr)
                t isa AbstractTensorMap && return t
            end
        end
    end
    return nothing
end
_ref_tensor(::Any) = nothing

# Upgrade default tensor contraction backend to cached cuTENSOR on GPU when supported by MPSKit.
@inline function _effective_backend(backend, ref)
    t = _ref_tensor(ref)
    if !isnothing(t) && isdefined(MPSKit, :_with_cached_cutensor)
        return MPSKit._with_cached_cutensor(backend, t)
    end
    return backend
end

# Concrete callable wrapper replacing anonymous closures over `EffectiveExcitationHamiltonian`.
struct _ExcitationOp{H, E, B}
    H_eff::H
    alg_environments::E
    backend::B
end
@inline (op::_ExcitationOp)(x) = op.H_eff(x, op.alg_environments; backend = op.backend)

# Float64-accumulated squared norm using MPSKit's single-launch GPU kernel when available.
@inline function _tensor_norm2_f64(t)
    if isdefined(MPSKit, :_tensor_norm2_f64)
        return MPSKit._tensor_norm2_f64(t)
    end
    return Float64(LinearAlgebra.norm(t))^2
end

function _qp_norm(qp::MPSKit.QP)
    acc = 0.0
    for x in qp.Xs
        acc += _tensor_norm2_f64(x)
    end
    return sqrt(acc)
end

# Check for zero imaginary parts without scalar GPU indexing (`CUDA.allowscalar(false)` safe).
@inline _is_zero_imag(::Real) = true
@inline _is_zero_imag(x::Complex) = iszero(imag(x))
_all_zero_imag(::AbstractArray{<:Real}) = true
_all_zero_imag(data::AbstractArray{<:Complex}) = all(_is_zero_imag, data)

@inline _target_eltype(::TensorMap, ::Type{Tr}) where {Tr <: Complex} = complex(real(Tr))
@inline _target_eltype(::TensorMap{<:Real}, ::Type{Tr}) where {Tr <: Real} = Tr
@inline function _target_eltype(W::TensorMap{<:Complex}, ::Type{Tr}) where {Tr <: Real}
    return _all_zero_imag(W.data) ? Tr : complex(Tr)
end

function _convert_storage(
        W::TensorMap{T, S, N₁, N₂, A}, ref::TensorMap{Tr, Sr, M₁, M₂, Ar}, ::Type{Tt}
    ) where {T, S, N₁, N₂, A, Tr, Sr, M₁, M₂, Ar, Tt <: Number}
    M = TensorKit.similarstoragetype(Ar, Tt)
    if T === Tt && A === M
        return W
    end
    dst = similar(ref.data, Tt, length(W.data))
    if T === Tt
        copyto!(dst, W.data)
    elseif W.data isa Array && dst isa Array
        if Tt <: Real && T <: Complex
            @. dst = Tt(real(W.data))
        else
            @. dst = Tt(W.data)
        end
    elseif W.data isa Array
        # Convert on CPU before H2D transfer so e.g. `CuArray{ComplexF64}` is never allocated.
        src = (Tt <: Real && T <: Complex) ? Tt.(real.(W.data)) : Tt.(W.data)
        copyto!(dst, src)
    elseif !(dst isa Array)
        if Tt <: Real && T <: Complex
            @. dst = Tt(real(W.data))
        else
            @. dst = Tt(W.data)
        end
    else
        host = Array(W.data)
        if Tt <: Real && T <: Complex
            @. dst = Tt(real(host))
        else
            @. dst = Tt(host)
        end
    end
    return TensorMap{Tt}(dst, space(W))
end

# Adapt a small local MPO tensor `W` to match the storage backend and precision of `ref`.
function _match_storage(
        W::TensorMap{T, S, N₁, N₂, A}, ref::TensorMap{Tr, Sr, M₁, M₂, Ar}
    ) where {T, S, N₁, N₂, A, Tr, Sr, M₁, M₂, Ar}
    Tt = _target_eltype(W, Tr)
    return _convert_storage(W, ref, Tt)
end
_match_storage(W::AbstractTensorMap, ::AbstractTensorMap) = W

# Promote a non-host (GPU) tensor to `Tt` when contracting/adding with `Tt`, since `cuTENSOR`
# does not support mixed `(ComplexF32, Float32, ComplexF32)` contractions; no-op on CPU or matching eltype.
@inline function _ensure_gpu_eltype(t::TensorMap{T}, ::Type{Tt}) where {T, Tt <: Number}
    (t.data isa Array || T === Tt) && return t
    return _convert_storage(t, t, Tt)
end
@inline _ensure_gpu_eltype(t::AbstractTensorMap, ::Type) = t

# On GPU without forked MPSKit's `CachedCuTENSORBackend`, `cuTENSOR` requires matching scalar types
# across `H`, `phi.left_gs`, `phi.right_gs`, `phi.VLs`/`VRs`, and `phi.Xs` in `EffectiveExcitationHamiltonian`.
function _gpu_uniform_complex(H, phi::MPSKit.QP, lenvs = nothing, renvs = nothing; force_complex::Bool = false)
    t = _ref_tensor(phi)
    if isnothing(t) || t.data isa Array || isdefined(MPSKit, :_with_cached_cutensor)
        return H, phi, lenvs, renvs
    end
    need_c = force_complex || scalartype(phi) <: Complex || scalartype(H) <: Complex
    need_c || return H, phi, lenvs, renvs
    TC = complex(real(scalartype(phi)))
    needs_gs = scalartype(phi.left_gs) <: Real || scalartype(phi.right_gs) <: Real
    needs_H = scalartype(H) <: Real
    needs_phi = scalartype(phi) <: Real
    (needs_gs || needs_H || needs_phi) || return H, phi, lenvs, renvs

    H_c = needs_H ? complex(H) : H
    lgs_c = scalartype(phi.left_gs) <: Real ? complex(phi.left_gs) : phi.left_gs
    rgs_c = if phi.left_gs === phi.right_gs
        lgs_c
    elseif scalartype(phi.right_gs) <: Real
        complex(phi.right_gs)
    else
        phi.right_gs
    end
    Xs_c = needs_phi ? [_ensure_gpu_eltype(x, TC) for x in phi.Xs] : phi.Xs
    phi_c = if phi isa MPSKit.LeftGaugedQP
        VLs_c = scalartype(first(phi.VLs)) <: Complex ? phi.VLs : [_ensure_gpu_eltype(v, TC) for v in phi.VLs]
        MPSKit.LeftGaugedQP(lgs_c, rgs_c, VLs_c, Xs_c, phi.momentum)
    else
        VRs_c = scalartype(first(phi.VRs)) <: Complex ? phi.VRs : [_ensure_gpu_eltype(v, TC) for v in phi.VRs]
        MPSKit.RightGaugedQP(lgs_c, rgs_c, Xs_c, VRs_c, phi.momentum)
    end
    lenvs_c = (isnothing(lenvs) || needs_gs || needs_H) ? nothing : lenvs
    renvs_c = (isnothing(renvs) || needs_gs || needs_H) ? nothing : renvs
    return H_c, phi_c, lenvs_c, renvs_c
end

function _match_storage_vec(
        Ws::AbstractVector{<:TensorMap{T, S, N₁, N₂, A}}, ref::TensorMap{Tr, Sr, M₁, M₂, Ar}
    ) where {T, S, N₁, N₂, A, Tr, Sr, M₁, M₂, Ar}
    Tt = if Tr <: Complex
        complex(real(Tr))
    elseif T <: Real
        Tr
    else
        all(W -> _all_zero_imag(W.data), Ws) ? Tr : complex(Tr)
    end
    M = TensorKit.similarstoragetype(Ar, Tt)
    if T === Tt && A === M
        return Ws
    end
    return map(W -> _convert_storage(W, ref, Tt), Ws)
end
function _match_storage_vec(Ws::AbstractVector, ref::TensorMap{Tr, Sr, M₁, M₂, Ar}) where {Tr, Sr, M₁, M₂, Ar}
    isempty(Ws) && return Ws
    Tt = if Tr <: Complex
        complex(real(Tr))
    else
        all(W -> W isa TensorMap && (scalartype(W) <: Real || _all_zero_imag(W.data)), Ws) ? Tr : complex(Tr)
    end
    return map(W -> W isa TensorMap ? _convert_storage(W, ref, Tt) : _match_storage(W, ref), Ws)
end
_match_storage_vec(Ws::AbstractVector, ref::AbstractTensorMap) = map(W -> _match_storage(W, ref), Ws)

# Convert time step/argument `dt` to match the precision of `ref` without promoting Float32 to Float64.
@inline _match_dt(dt::Complex, ref) = convert(complex(real(scalartype(ref))), dt)
@inline _match_dt(dt::Number, ref) = convert(real(scalartype(ref)), dt)

_retol(a::KrylovKit.Lanczos, tol) = KrylovKit.Lanczos(a.orth, a.krylovdim, a.maxiter, tol, a.eager, a.verbosity)
_retol(a::KrylovKit.Arnoldi, tol) = KrylovKit.Arnoldi(a.orth, a.krylovdim, a.maxiter, tol, a.eager, a.verbosity)

# Clamp untouched default Krylov integrators for lower-precision states (e.g. Float32/ComplexF32)
# to `eps(T)^(3/4)`, matching forked `MPSKit._precision_integrator`.
function _effective_integrator(integrator, ref)
    t = _ref_tensor(ref)
    !isnothing(t) && isdefined(MPSKit, :_precision_integrator) && return MPSKit._precision_integrator(integrator, t)
    integrator isa Union{KrylovKit.Lanczos, KrylovKit.Arnoldi} || return integrator
    T = real(scalartype(something(t, ref)))
    T === Float64 && return integrator
    tol_floor = Float64(eps(T)^(3 / 4))
    is_default = (integrator == MPSKit.Defaults.alg_expsolve(; ishermitian = integrator isa KrylovKit.Lanczos))
    return (is_default && integrator.tol < tol_floor) ? _retol(integrator, oftype(integrator.tol, tol_floor)) : integrator
end
