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

# Adapt a small local MPO tensor `W` to match the storage backend of `ref` using pure TensorKit
# (preserving the element type `T` of `W` rather than converting to `Tr`).
function _match_storage(
        W::TensorMap{T, S, N₁, N₂, A}, ref::TensorMap{Tr, Sr, M₁, M₂, Ar}
    ) where {T, S, N₁, N₂, A, Tr, Sr, M₁, M₂, Ar}
    M = TensorKit.similarstoragetype(Ar, T)
    A === M && return W
    dst = similar(ref.data, T, length(W.data))
    copyto!(dst, W.data)
    return TensorMap{T}(dst, space(W))
end
_match_storage(W::AbstractTensorMap, ::AbstractTensorMap) = W

function _match_storage_vec(Ws::AbstractVector{<:TensorMap{T, S, N₁, N₂, A}}, ref::TensorMap{Tr, Sr, M₁, M₂, Ar}) where {T, S, N₁, N₂, A, Tr, Sr, M₁, M₂, Ar}
    M = TensorKit.similarstoragetype(Ar, T)
    A === M && return Ws
    return map(W -> _match_storage(W, ref), Ws)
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
