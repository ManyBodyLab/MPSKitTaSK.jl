# Compatibility and device-adaptation helpers for GPU execution and forked
# MPSKit.jl / KrylovKit.jl integration.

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

# Check whether an array resides on CPU host memory (including host views).
@inline _is_host_array(::Array) = true
@inline _is_host_array(x::SubArray) = _is_host_array(parent(x))
@inline _is_host_array(::Any) = false

@inline _is_host_storage(::Type{<:Array}) = true
@inline _is_host_storage(::Type{<:SubArray{<:Any, <:Any, P}}) where {P} = _is_host_storage(P)
@inline _is_host_storage(::Type) = false

# Check whether a quasiparticle state stores its variational `Xs` tensors in CPU host memory.
@inline function _is_host_qp(qp::MPSKit.QP)
    isempty(qp.Xs) && return true
    t = first(qp.Xs)
    return t isa TensorMap ? _is_host_array(t.data) : _is_host_storage(TensorKit.storagetype(t))
end

_host_tensormap_type(::Type{<:TensorMap{<:Any, S, N₁, N₂}}, ::Type{T}) where {S, N₁, N₂, T} =
    TensorMap{T, S, N₁, N₂, Vector{T}}
_host_tensormap_type(::Type, ::Type) = TensorMap

# Copy variational `Xs` data buffers of `qp` into newly allocated host `Vector{T}`s.
function _offload_xs_to_host(qp::MPSKit.QP)
    T = scalartype(qp)
    bufs = Vector{Vector{T}}(undef, length(qp.Xs))
    @inbounds for i in eachindex(qp.Xs)
        x = qp.Xs[i]
        src = x isa TensorMap ? x.data : convert(TensorMap, x).data
        dst = Vector{T}(undef, length(src))
        copyto!(dst, src)
        bufs[i] = dst
    end
    return bufs
end

@inline _tensor_data_length(x::TensorMap) = length(x.data)
@inline _tensor_data_length(x::AbstractTensorMap) = length(convert(TensorMap, x).data)

function _qp_site_lengths(qp::MPSKit.QP)
    lens = Vector{Int}(undef, length(qp.Xs))
    @inbounds for i in eachindex(qp.Xs)
        lens[i] = _tensor_data_length(qp.Xs[i])
    end
    return lens
end

# Allocate a single reusable host buffer matching the variational `Xs` tensors of `qp`.
function _alloc_host_xs_buf(qp::MPSKit.QP)
    T = scalartype(qp)
    bufs = Vector{Vector{T}}(undef, length(qp.Xs))
    @inbounds for i in eachindex(qp.Xs)
        bufs[i] = Vector{T}(undef, _tensor_data_length(qp.Xs[i]))
    end
    return bufs
end

# Copy variational `Xs` data buffers of `qp` into pre-allocated host `bufs` (zero host allocations).
function _offload_xs_into_host!(bufs::Vector{Vector{T}}, qp::MPSKit.QP) where {T}
    length(bufs) == length(qp.Xs) || throw(
        DimensionMismatch("host buffer site count ($(length(bufs))) != QP site count ($(length(qp.Xs)))")
    )
    @inbounds for i in eachindex(qp.Xs, bufs)
        x = qp.Xs[i]
        src = x isa TensorMap ? x.data : convert(TensorMap, x).data
        dst = bufs[i]
        length(dst) == length(src) || throw(
            DimensionMismatch("host buffer site $i length ($(length(dst))) != QP tensor length ($(length(src)))")
        )
        copyto!(dst, src)
    end
    return bufs
end

# Copy host `Xs` buffers into an existing reusable device staging `QP` without allocating on device.
function _stage_host_to_qp!(q_dev::MPSKit.QP, bufs::Vector{Vector{T}}) where {T}
    @inbounds for i in eachindex(q_dev.Xs, bufs)
        x = q_dev.Xs[i]
        if x isa TensorMap
            copyto!(x.data, bufs[i])
        else
            copy!(x, TensorMap{T}(bufs[i], space(x)))
        end
    end
    return q_dev
end

# Deterministic device-memory release for dead GPU tensors and `QP` variational buffers (`Xs` only —
# never touches shared `left_gs`, `right_gs`, or `VLs`/`VRs`). Uses forked `MPSKit._free_temp_gpu_tensor!`
# when available so GPU buffers return to CUDA's memory pool immediately without waiting on Julia GC;
# safe no-op on CPU and on upstream MPSKit without the hook.
@inline function _free_gpu_tensor!(t)
    isdefined(MPSKit, :_free_temp_gpu_tensor!) && MPSKit._free_temp_gpu_tensor!(t)
    return nothing
end

function _free_qp_xs!(qp::MPSKit.QP)
    if isdefined(MPSKit, :_free_temp_gpu_tensor!)
        @inbounds for x in qp.Xs
            MPSKit._free_temp_gpu_tensor!(x)
        end
    end
    return nothing
end

# Release `EffectiveExcitationHamiltonian` scratch buffers/caches when supported by MPSKit.
@inline function _release_excitation_op!(H_eff)
    isdefined(MPSKit, :release!) && MPSKit.release!(H_eff)
    return nothing
end

# Detect optional `storage` keyword support on `EffectiveExcitationHamiltonian` (present on
# forked MPSKit with disk-backed environments, absent on upstream public MPSKit v0.14.2).
@inline function _supports_excitation_storage()
    return hasfield(Base.unwrap_unionall(MPSKit.EffectiveExcitationHamiltonian), :storage) ||
        any(m -> :storage in Base.kwarg_decl(m), methods(MPSKit.EffectiveExcitationHamiltonian))
end

@inline function _build_effective_excitation_hamiltonian(
        H, lenvs, renvs, E, qp_storage = nothing
    )
    if !isnothing(qp_storage)
        if _supports_excitation_storage()
            return MPSKit.EffectiveExcitationHamiltonian(H, lenvs, renvs, E; storage = qp_storage)
        end
        @warn "MPSKit.EffectiveExcitationHamiltonian does not support `storage`; ignoring `qp_storage`." maxlog = 1
    end
    return MPSKit.EffectiveExcitationHamiltonian(H, lenvs, renvs, E)
end

function _host_xs_from_bufs(template::MPSKit.QP, bufs::Vector{Vector{T}}) where {T}
    T_host = _host_tensormap_type(eltype(template.Xs), T)
    Xs_host = Vector{T_host}(undef, length(bufs))
    @inbounds for i in eachindex(bufs)
        Xs_host[i] = TensorMap{T}(bufs[i], space(template.Xs[i]))
    end
    return Xs_host
end

@inline function _to_host_tensor(t::TensorMap{T}) where {T}
    _is_host_array(t.data) && return t
    dst = Vector{T}(undef, length(t.data))
    copyto!(dst, t.data)
    return TensorMap{T}(dst, space(t))
end
@inline _to_host_tensor(t::AbstractTensorMap) = _to_host_tensor(convert(TensorMap, t))
@inline _to_host_tensor(::Missing) = missing

function _to_host_mps(mps::MPSKit.FiniteMPS{A, B}) where {A, B}
    t = _ref_tensor(mps)
    if !isnothing(t) && (t isa TensorMap ? _is_host_array(t.data) : _is_host_storage(TensorKit.storagetype(t)))
        return mps
    end
    TA = _host_tensormap_type(A, scalartype(A))
    TB = _host_tensormap_type(B, scalartype(B))
    ALs = map!(_to_host_tensor, Vector{Union{Missing, TA}}(undef, length(mps.ALs)), mps.ALs)
    ARs = map!(_to_host_tensor, Vector{Union{Missing, TA}}(undef, length(mps.ARs)), mps.ARs)
    ACs = map!(_to_host_tensor, Vector{Union{Missing, TA}}(undef, length(mps.ACs)), mps.ACs)
    Cs = map!(_to_host_tensor, Vector{Union{Missing, TB}}(undef, length(mps.Cs)), mps.Cs)
    return MPSKit.FiniteMPS{TA, TB}(ALs, ARs, ACs, Cs)
end
function _to_host_mps(mps::MPSKit.InfiniteMPS)
    t = _ref_tensor(mps)
    if !isnothing(t) && (t isa TensorMap ? _is_host_array(t.data) : _is_host_storage(TensorKit.storagetype(t)))
        return mps
    end
    AL = MPSKit.PeriodicArray(map(_to_host_tensor, mps.AL.data))
    AR = MPSKit.PeriodicArray(map(_to_host_tensor, mps.AR.data))
    C = MPSKit.PeriodicArray(map(_to_host_tensor, mps.C.data))
    AC = MPSKit.PeriodicArray(map(_to_host_tensor, mps.AC.data))
    return MPSKit.InfiniteMPS{eltype(AL), eltype(C)}(AL, AR, C, AC)
end
_to_host_mps(mps) = mps

function _to_host_tensor_vec(ts::Vector{T1}) where {T1}
    T_host = _host_tensormap_type(T1, scalartype(T1))
    out = Vector{T_host}(undef, length(ts))
    @inbounds for i in eachindex(ts)
        out[i] = _to_host_tensor(ts[i])
    end
    return out
end

# Build a single host-backed `QP` template (converting `left_gs`, `right_gs`, `VLs`/`VRs` once)
# to be shared by reference across `phi0` and all `basis[j]` vectors when `store_basis = true`.
function _to_host_template(qp::MPSKit.LeftGaugedQP)
    lgs_h = _to_host_mps(qp.left_gs)
    rgs_h = qp.right_gs === qp.left_gs ? lgs_h : _to_host_mps(qp.right_gs)
    VLs_h = _to_host_tensor_vec(qp.VLs)
    return MPSKit.LeftGaugedQP(lgs_h, rgs_h, VLs_h, qp.Xs, qp.momentum)
end
function _to_host_template(qp::MPSKit.RightGaugedQP)
    lgs_h = _to_host_mps(qp.left_gs)
    rgs_h = qp.right_gs === qp.left_gs ? lgs_h : _to_host_mps(qp.right_gs)
    VRs_h = _to_host_tensor_vec(qp.VRs)
    return MPSKit.RightGaugedQP(lgs_h, rgs_h, qp.Xs, VRs_h, qp.momentum)
end

# Wrap host `Vector{T}` buffers as a host-backed `QP` sharing the host template's ground state and nullspaces.
function _wrap_host_qp(template::MPSKit.LeftGaugedQP, bufs::Vector{Vector{T}}) where {T}
    Xs_host = _host_xs_from_bufs(template, bufs)
    return MPSKit.LeftGaugedQP(template.left_gs, template.right_gs, template.VLs, Xs_host, template.momentum)
end
function _wrap_host_qp(template::MPSKit.RightGaugedQP, bufs::Vector{Vector{T}}) where {T}
    Xs_host = _host_xs_from_bufs(template, bufs)
    return MPSKit.RightGaugedQP(template.left_gs, template.right_gs, Xs_host, template.VRs, template.momentum)
end

@inline _convert_tensor_eltype(t::TensorMap, ::Type{Tt}) where {Tt <: Number} = _convert_storage(t, t, Tt)
@inline _convert_tensor_eltype(t::AbstractTensorMap, ::Type{Tt}) where {Tt <: Number} =
    _convert_tensor_eltype(convert(TensorMap, t), Tt)
@inline _convert_tensor_eltype(::Missing, ::Type) = missing

function _convert_mps_eltype(mps::MPSKit.FiniteMPS, ::Type{Tt}) where {Tt <: Number}
    scalartype(mps) === Tt && return mps
    t_ref = _ref_tensor(mps)
    isnothing(t_ref) && return mps
    ALs = [_convert_tensor_eltype(t, Tt) for t in mps.ALs]
    ARs = [_convert_tensor_eltype(t, Tt) for t in mps.ARs]
    ACs = [_convert_tensor_eltype(t, Tt) for t in mps.ACs]
    Cs = [_convert_tensor_eltype(t, Tt) for t in mps.Cs]
    TA = typeof(first(t for t in ALs if !ismissing(t)))
    TB = typeof(first(t for t in Cs if !ismissing(t)))
    return MPSKit.FiniteMPS{TA, TB}(
        Vector{Union{Missing, TA}}(ALs),
        Vector{Union{Missing, TA}}(ARs),
        Vector{Union{Missing, TA}}(ACs),
        Vector{Union{Missing, TB}}(Cs),
    )
end
_convert_mps_eltype(mps::MPSKit.InfiniteMPS, ::Type{Tt}) where {Tt <: Complex} =
    scalartype(mps) === Tt ? mps : complex(mps)
_convert_mps_eltype(mps, ::Type) = mps

function _promote_qp_to_complex(qp::MPSKit.LeftGaugedQP, ::Type{TC}) where {TC <: Complex}
    scalartype(qp) === TC && return qp
    lgs_c = _convert_mps_eltype(qp.left_gs, TC)
    rgs_c = qp.right_gs === qp.left_gs ? lgs_c : _convert_mps_eltype(qp.right_gs, TC)
    VLs_c = [_convert_tensor_eltype(v, TC) for v in qp.VLs]
    Xs_c = [_convert_tensor_eltype(x, TC) for x in qp.Xs]
    return MPSKit.LeftGaugedQP(lgs_c, rgs_c, VLs_c, Xs_c, qp.momentum)
end
function _promote_qp_to_complex(qp::MPSKit.RightGaugedQP, ::Type{TC}) where {TC <: Complex}
    scalartype(qp) === TC && return qp
    lgs_c = _convert_mps_eltype(qp.left_gs, TC)
    rgs_c = qp.right_gs === qp.left_gs ? lgs_c : _convert_mps_eltype(qp.right_gs, TC)
    VRs_c = [_convert_tensor_eltype(v, TC) for v in qp.VRs]
    Xs_c = [_convert_tensor_eltype(x, TC) for x in qp.Xs]
    return MPSKit.RightGaugedQP(lgs_c, rgs_c, Xs_c, VRs_c, qp.momentum)
end

# Check whether an environment object stores complex tensors (compatible with upstream & forked MPSKit).
_envs_is_complex(::Nothing) = false
function _envs_is_complex(envs)
    if hasproperty(envs, :GLs) && !isempty(envs.GLs)
        g = first(envs.GLs)
        g isa AbstractTensorMap && return scalartype(g) <: Complex
    end
    if hasproperty(envs, :ldependencies) && !isempty(envs.ldependencies)
        t = first(envs.ldependencies)
        t isa AbstractTensorMap && return scalartype(t) <: Complex
    end
    hasproperty(envs, :envs) && return any(_envs_is_complex, envs.envs)
    return false
end

function _convert_storage(
        W::TensorMap{T, S, N₁, N₂, A}, ref::TensorMap{Tr, Sr, M₁, M₂, Ar}, ::Type{Tt}
    ) where {T, S, N₁, N₂, A, Tr, Sr, M₁, M₂, Ar, Tt <: Number}
    M = TensorKit.similarstoragetype(Ar, Tt)
    if T === Tt && A === M
        return W
    end
    dst = similar(ref.data, Tt, length(W.data))
    src_host = _is_host_array(W.data)
    dst_host = _is_host_array(dst)
    if T === Tt
        copyto!(dst, W.data)
    elseif src_host && dst_host
        if Tt <: Real && T <: Complex
            @. dst = Tt(real(W.data))
        else
            @. dst = Tt(W.data)
        end
    elseif src_host
        # Convert on CPU before H2D transfer so e.g. `CuArray{ComplexF64}` is never allocated.
        src = (Tt <: Real && T <: Complex) ? Tt.(real.(W.data)) : Tt.(W.data)
        copyto!(dst, src)
    elseif !dst_host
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
    if Tr <: Complex
        return _convert_storage(W, ref, complex(real(Tr)))
    elseif T <: Real || _all_zero_imag(W.data)
        return _convert_storage(W, ref, Tr)
    else
        return _convert_storage(W, ref, complex(Tr))
    end
end
_match_storage(W::AbstractTensorMap, ::AbstractTensorMap) = W

# Promote a non-host (GPU) tensor to `Tt` when contracting/adding with `Tt`, since `cuTENSOR`
# does not support mixed `(ComplexF32, Float32, ComplexF32)` contractions; no-op on CPU or matching eltype.
@inline function _ensure_gpu_eltype(t::TensorMap{T}, ::Type{Tt}) where {T, Tt <: Number}
    (_is_host_array(t.data) || T === Tt) && return t
    return _convert_storage(t, t, Tt)
end
@inline _ensure_gpu_eltype(t::AbstractTensorMap, ::Type) = t

# On GPU without forked MPSKit's `CachedCuTENSORBackend`, `cuTENSOR` requires matching scalar types
# across `H`, `phi.left_gs`, `phi.right_gs`, `phi.VLs`/`VRs`, and `phi.Xs` in `EffectiveExcitationHamiltonian`.
function _gpu_uniform_complex(H, phi::MPSKit.QP, lenvs = nothing, renvs = nothing; force_complex::Bool = false)
    t = _ref_tensor(phi)
    if isnothing(t) || _is_host_array(t.data) || isdefined(MPSKit, :_with_cached_cutensor)
        return H, phi, lenvs, renvs
    end
    need_c = force_complex || scalartype(phi) <: Complex || scalartype(H) <: Complex ||
        _envs_is_complex(lenvs) || _envs_is_complex(renvs)
    need_c || return H, phi, lenvs, renvs
    TC = complex(real(scalartype(phi)))
    needs_gs = scalartype(phi.left_gs) <: Real || scalartype(phi.right_gs) <: Real
    needs_H = scalartype(H) <: Real
    needs_phi = scalartype(phi) <: Real
    TV = phi isa MPSKit.LeftGaugedQP ? scalartype(eltype(phi.VLs)) : scalartype(eltype(phi.VRs))
    needs_V = !(TV <: Complex && TV === TC)
    (needs_gs || needs_H || needs_phi || needs_V) || return H, phi, lenvs, renvs

    H_c = needs_H ? complex(H) : H
    lgs_c = scalartype(phi.left_gs) <: Real ? complex(phi.left_gs) : phi.left_gs
    rgs_c = if phi.left_gs === phi.right_gs
        lgs_c
    elseif scalartype(phi.right_gs) <: Real
        complex(phi.right_gs)
    else
        phi.right_gs
    end
    Xs_c = needs_phi ? map(x -> _ensure_gpu_eltype(x, TC), phi.Xs) : phi.Xs
    phi_c = if phi isa MPSKit.LeftGaugedQP
        VLs_c = needs_V ? map(v -> _ensure_gpu_eltype(v, TC), phi.VLs) : phi.VLs
        MPSKit.LeftGaugedQP(lgs_c, rgs_c, VLs_c, Xs_c, phi.momentum)
    else
        VRs_c = needs_V ? map(v -> _ensure_gpu_eltype(v, TC), phi.VRs) : phi.VRs
        MPSKit.RightGaugedQP(lgs_c, rgs_c, Xs_c, VRs_c, phi.momentum)
    end
    lenvs_c = (isnothing(lenvs) || needs_gs || needs_H) ? nothing : lenvs
    renvs_c = (isnothing(renvs) || needs_gs || needs_H) ? nothing : renvs
    return H_c, phi_c, lenvs_c, renvs_c
end

function _convert_storage_vec(
        Ws::AbstractVector{<:TensorMap{T, S, N₁, N₂, A}}, ref::TensorMap{Tr, Sr, M₁, M₂, Ar}, ::Type{Tt}
    ) where {T, S, N₁, N₂, A, Tr, Sr, M₁, M₂, Ar, Tt <: Number}
    M = TensorKit.similarstoragetype(Ar, Tt)
    if T === Tt && A === M
        return Ws
    end
    return map(W -> _convert_storage(W, ref, Tt), Ws)
end
function _match_storage_vec(
        Ws::AbstractVector{<:TensorMap{T, S, N₁, N₂, A}}, ref::TensorMap{Tr, Sr, M₁, M₂, Ar}
    ) where {T, S, N₁, N₂, A, Tr, Sr, M₁, M₂, Ar}
    if Tr <: Complex
        return _convert_storage_vec(Ws, ref, complex(real(Tr)))
    elseif T <: Real || all(W -> _all_zero_imag(W.data), Ws)
        return _convert_storage_vec(Ws, ref, Tr)
    else
        return _convert_storage_vec(Ws, ref, complex(Tr))
    end
end
function _match_storage_vec(Ws::AbstractVector, ref::TensorMap{Tr, Sr, M₁, M₂, Ar}) where {Tr, Sr, M₁, M₂, Ar}
    isempty(Ws) && return Ws
    if Tr <: Complex
        Tc = complex(real(Tr))
        return map(W -> W isa TensorMap ? _convert_storage(W, ref, Tc) : _match_storage(W, ref), Ws)
    elseif all(W -> W isa TensorMap && (scalartype(W) <: Real || _all_zero_imag(W.data)), Ws)
        return map(W -> W isa TensorMap ? _convert_storage(W, ref, Tr) : _match_storage(W, ref), Ws)
    else
        Tc = complex(Tr)
        return map(W -> W isa TensorMap ? _convert_storage(W, ref, Tc) : _match_storage(W, ref), Ws)
    end
end
_match_storage_vec(Ws::AbstractVector, ref::AbstractTensorMap) = map(W -> _match_storage(W, ref), Ws)

# Convert time step/argument `dt` to match the precision of `ref` without promoting Float32 to Float64.
@inline _match_dt(dt::Complex, ref) = convert(complex(real(scalartype(ref))), dt)
@inline _match_dt(dt::Number, ref) = convert(real(scalartype(ref)), dt)

function _retol(a::KrylovKit.Lanczos, tol)
    return KrylovKit.Lanczos(a.orth, a.krylovdim, a.maxiter, tol, a.eager, a.verbosity, a.basis)
end
function _retol(a::KrylovKit.Arnoldi, tol)
    return KrylovKit.Arnoldi(a.orth, a.krylovdim, a.maxiter, tol, a.eager, a.verbosity, a.basis)
end

function _reset_default_basis(a::KrylovKit.Lanczos)
    return KrylovKit.Lanczos(
        a.orth, a.krylovdim, a.maxiter, a.tol, a.eager, a.verbosity, KrylovKit.KrylovDefaults.basis
    )
end
function _reset_default_basis(a::KrylovKit.Arnoldi)
    return KrylovKit.Arnoldi(
        a.orth, a.krylovdim, a.maxiter, a.tol, a.eager, a.verbosity, KrylovKit.KrylovDefaults.basis
    )
end

# Resolve a Krylov basis spec for a TaSK Lanczos solve: explicit non-default `basis` wins;
# otherwise, when `MPSKit.Defaults.krylov_basis_storage()` is opted in, map the environment
# storage (`DiskStorage` -> `MmapBasisSpec`, `HostEnvStorage` -> `HostStagedBasisSpec`) via
# `MPSKit._storage_basis_spec`, staying on `OrthonormalBasisSpec()` by default.
function _effective_task_basis(basis::KrylovKit.AbstractBasisSpec, storage, phi, H)
    basis isa KrylovKit.OrthonormalBasisSpec || return basis
    storage isa MPSKit.EnvironmentStorage || return basis
    MPSKit.Defaults.krylov_basis_storage() || return basis
    return MPSKit._storage_basis_spec(storage, phi, H, phi)
end

# Clamp untouched default Krylov integrators for lower-precision states (e.g. Float32/ComplexF32)
# to `eps(T)^(3/4)` via `MPSKit._precision_integrator`, and optionally attach a storage-driven
# basis via `MPSKit.resolve_environment_solver` when `storage` is provided and
# `MPSKit.Defaults.krylov_basis_storage()` is enabled.
function _effective_integrator(integrator, ref; storage = nothing, H = nothing)
    t = _ref_tensor(ref)
    alg = if !isnothing(t)
        MPSKit._precision_integrator(integrator, t)
    elseif integrator isa Union{KrylovKit.Lanczos, KrylovKit.Arnoldi}
        T = real(scalartype(ref))
        if T === Float64
            integrator
        else
            tol_floor = Float64(eps(T)^(3 / 4))
            is_default = (
                _reset_default_basis(integrator) ==
                    MPSKit.Defaults.alg_expsolve(; ishermitian = integrator isa KrylovKit.Lanczos)
            )
            (is_default && integrator.tol < tol_floor) ?
                _retol(integrator, oftype(integrator.tol, tol_floor)) : integrator
        end
    else
        integrator
    end
    if !isnothing(storage) && storage isa MPSKit.EnvironmentStorage
        alg = MPSKit.resolve_environment_solver(alg, ref, H, ref; storage = storage)
    end
    return alg
end
