# Disk-backed Krylov basis storage (`O(1)` host RAM) and resumable mid-Krylov checkpointing.
# Uses a self-describing flat binary format with atomic `.tmp` + `fsync` + `mv` writes and zero extra
# deps (no `Serialization`/`.jls`). Designed for local POSIX filesystems only (not gcsfuse).

const _VEC_MAGIC = (UInt8('M'), UInt8('K'), UInt8('T'), UInt8('V'))
const _STATE_MAGIC = (UInt8('M'), UInt8('K'), UInt8('T'), UInt8('S'))
const _CKPT_FORMAT_VERSION = UInt32(2)
const _CKPT_ENDIAN_MARKER = UInt32(0x01020304)

@inline _eltype_tag(::Type{Float32}) = UInt8(1)
@inline _eltype_tag(::Type{Float64}) = UInt8(2)
@inline _eltype_tag(::Type{ComplexF32}) = UInt8(3)
@inline _eltype_tag(::Type{ComplexF64}) = UInt8(4)
@inline _eltype_tag(::Type{Float16}) = UInt8(5)
@inline _eltype_tag(::Type{ComplexF16}) = UInt8(6)
@inline _eltype_tag(::Type{T}) where {T} =
    throw(ArgumentError("disk_basis / checkpointing does not support scalar type $T"))

function _tag_to_eltype(tag::UInt8)
    tag == UInt8(1) && return Float32
    tag == UInt8(2) && return Float64
    tag == UInt8(3) && return ComplexF32
    tag == UInt8(4) && return ComplexF64
    tag == UInt8(5) && return Float16
    tag == UInt8(6) && return ComplexF16
    throw(ArgumentError("Unknown checkpoint scalar eltype tag: $tag"))
end

@inline _orth_tag(::KrylovKit.ModifiedGramSchmidt) = (UInt8(1), 0.0)
@inline _orth_tag(::KrylovKit.ModifiedGramSchmidt2) = (UInt8(2), 0.0)
@inline _orth_tag(o::KrylovKit.ModifiedGramSchmidtIR) = (UInt8(3), Float64(o.η))
@inline _orth_tag(::KrylovKit.ClassicalGramSchmidt) = (UInt8(4), 0.0)
@inline _orth_tag(::KrylovKit.ClassicalGramSchmidt2) = (UInt8(5), 0.0)
@inline _orth_tag(o::KrylovKit.ClassicalGramSchmidtIR) = (UInt8(6), Float64(o.η))
@inline _orth_tag(o) =
    throw(ArgumentError("offload_basis / checkpointing does not support orthogonalizer of type $(typeof(o))"))

@inline _basis_vec_path(dir::AbstractString, k::Int) = joinpath(dir, "v_$(lpad(k, 4, '0')).bin")
@inline _w_step_path(dir::AbstractString, k::Int) = joinpath(dir, "w_$(lpad(k, 4, '0')).bin")
@inline _ckpt_state_path(dir::AbstractString) = joinpath(dir, "lanczos_state.bin")

# ---------------------------------------------------------------------------
# POSIX / tmpfs / gcsfuse filesystem guards (pure mount parser for unit tests)
# ---------------------------------------------------------------------------

function _unescape_mount_field(s::AbstractString)::String
    occursin('\\', s) || return String(s)
    return replace(
        s,
        r"\\(040|011|012|134)" => function (m)
            m == "\\040" && return " "
            m == "\\011" && return "\t"
            m == "\\012" && return "\n"
            return "\\"
        end,
    )
end

_parse_proc_mounts(io::IO) = _parse_proc_mounts(eachline(io))
function _parse_proc_mounts(lines)
    entries = Tuple{String, String, String}[]
    for line in lines
        parts = split(line)
        (length(parts) >= 3 && !startswith(parts[1], '#')) || continue
        source = _unescape_mount_field(parts[1])
        mnt = _unescape_mount_field(parts[2])
        fstype = _unescape_mount_field(parts[3])
        push!(entries, (mnt, source, fstype))
    end
    return entries
end

function _deepest_existing_path(path::AbstractString)::String
    p = abspath(String(path))
    while !ispath(p)
        parent = dirname(p)
        parent == p && return p
        p = parent
    end
    return try
        abspath(realpath(p))
    catch err
        err isa Union{Base.IOError, SystemError} || rethrow()
        p
    end
end

function _mount_info(
        path::AbstractString; mounts_path::AbstractString = "/proc/mounts"
    )::Tuple{String, String}
    return try
        isfile(mounts_path) || return ("", "")
        entries = open(_parse_proc_mounts, mounts_path)
        realp = _deepest_existing_path(path)
        realp_cmp = realp == "/" ? "/" : rstrip(realp, '/')
        best_len = -1
        best_source = ""
        best_fstype = ""
        for (mnt, source, fstype) in entries
            mnt_cmp = mnt == "/" ? "/" : rstrip(mnt, '/')
            matched = (mnt_cmp == "/") ||
                (realp_cmp == mnt_cmp) ||
                startswith(realp_cmp, mnt_cmp * "/")
            if matched && length(mnt_cmp) >= best_len
                best_len = length(mnt_cmp)
                best_source = source
                best_fstype = fstype
            end
        end
        return (best_source, best_fstype)
    catch err
        err isa Union{Base.IOError, SystemError} || rethrow()
        return ("", "")
    end
end

function _is_tmpfs(path::AbstractString; mounts_path::AbstractString = "/proc/mounts")::Bool
    _, fstype = _mount_info(path; mounts_path = mounts_path)
    return fstype in ("tmpfs", "ramfs")
end

function _is_gcsfuse(path::AbstractString; mounts_path::AbstractString = "/proc/mounts")::Bool
    source, fstype = _mount_info(path; mounts_path = mounts_path)
    return fstype == "fuse.gcsfuse" ||
        occursin("gcsfuse", lowercase(fstype)) ||
        occursin("gcsfuse", lowercase(source))
end

function _check_local_posix_dir(
        dir::AbstractString,
        label::AbstractString;
        warn_tmpfs::Bool = true,
        mounts_path::AbstractString = "/proc/mounts",
    )
    if _is_gcsfuse(dir; mounts_path = mounts_path)
        throw(
            ArgumentError(
                "$label ($dir) is on a gcsfuse mount; local POSIX filesystem required " *
                "for atomic fsync+rename and streaming disk_basis."
            )
        )
    end
    if warn_tmpfs && _is_tmpfs(dir; mounts_path = mounts_path)
        @warn "$label ($dir) is on RAM-backed tmpfs/ramfs; disk_basis=true will consume host RAM." maxlog = 1
    end
    return nothing
end

function _has_enough_space(dir::AbstractString, min_free_bytes::Int64)::Bool
    return try
        Int64(Base.Filesystem.diskstat(dir).available) >= min_free_bytes
    catch err
        err isa Union{Base.IOError, SystemError} || rethrow()
        false
    end
end

function _make_basis_tempdir(;
        min_free_bytes::Int64 = Int64(16) * Int64(1024)^3,
        mounts_path::AbstractString = "/proc/mounts",
    )
    for var in ("MPSKIT_BASIS_DIR", "MPSKITDISK_TMPDIR", "MPSKIT_ENV_DIR")
        d = get(ENV, var, "")
        if !isempty(d)
            _check_local_posix_dir(d, var; warn_tmpfs = true, mounts_path = mounts_path)
            isdir(d) || mkpath(d)
            return mktempdir(d; prefix = "mpskittask_basis_")
        end
    end
    t = tempdir()
    if !_is_tmpfs(t; mounts_path = mounts_path) &&
            !_is_gcsfuse(t; mounts_path = mounts_path)
        isdir(t) || mkpath(t)
        if _has_enough_space(t, min_free_bytes)
            return mktempdir(t; prefix = "mpskittask_basis_")
        end
    end
    t_cmp = rstrip(abspath(t), '/')
    for var in ("SCRATCH", "TMPDIR")
        fb_raw = get(ENV, var, "")
        isempty(fb_raw) && continue
        fb = abspath(fb_raw)
        rstrip(fb, '/') == t_cmp && continue
        probe = isdir(fb) ? fb : dirname(fb)
        isdir(probe) || continue
        if _is_tmpfs(fb; mounts_path = mounts_path) || _is_gcsfuse(fb; mounts_path = mounts_path)
            continue
        end
        _has_enough_space(probe, min_free_bytes) || continue
        try
            fb_tmp = joinpath(fb, "tmp_mpskittask_basis")
            mkpath(fb_tmp)
            return mktempdir(fb_tmp; prefix = "mpskittask_basis_")
        catch err
            err isa Union{Base.IOError, SystemError} || rethrow()
        end
    end
    _check_local_posix_dir(t, "basis_dir"; warn_tmpfs = true, mounts_path = mounts_path)
    isdir(t) || mkpath(t)
    return mktempdir(t; prefix = "mpskittask_basis_")
end

function _fsync_dir(dir::AbstractString)
    @static if Sys.isunix()
        dfd = ccall(:open, Cint, (Cstring, Cint), String(dir), Base.Filesystem.JL_O_RDONLY)
        if dfd >= 0
            try
                ccall(:fsync, Cint, (Cint,), dfd)
            finally
                ccall(:close, Cint, (Cint,), dfd)
            end
        end
    end
    return nothing
end

# Atomic write via unique temp file + `flush` + `fsync` + `mv` + parent-dir `fsync`.
# Designed for local POSIX filesystems only (not gcsfuse).
function _atomic_write_file(f::F, path::AbstractString) where {F}
    tmp_path = "$(path).tmp.$(getpid()).$(string(rand(UInt32); base = 16, pad = 8))"
    try
        open(tmp_path, "w") do io
            f(io)
            flush(io)
            @static if Sys.isunix()
                ccall(:fsync, Cint, (Cint,), fd(io))
            end
        end
        mv(tmp_path, path; force = true)
        _fsync_dir(dirname(abspath(path)))
    catch
        rm(tmp_path; force = true)
        rethrow()
    end
    return path
end

function _cleanup_stale_w_files(ckpt_dir::AbstractString, keep_k::Int)
    keep_name = "w_$(lpad(keep_k, 4, '0')).bin"
    try
        for name in readdir(ckpt_dir)
            if startswith(name, "w_") && endswith(name, ".bin") && name != keep_name
                rm(joinpath(ckpt_dir, name); force = true)
            end
        end
    catch
        # Best-effort cleanup after `lanczos_state.bin` is already durably committed.
    end
    return nothing
end

function _expected_vec_file_bytes(::Type{TS}, site_lengths::Vector{Int}) where {TS}
    header_bytes = 4 + sizeof(UInt32) + sizeof(UInt32) + sizeof(UInt8) + sizeof(Int64) + sizeof(Int64) +
        length(site_lengths) * sizeof(Int64)
    payload_bytes = sum(site_lengths; init = 0) * sizeof(TS)
    return header_bytes + payload_bytes
end

function _write_vec_file_atomic(
        path::AbstractString, vec_host::Vector{Vector{TS}}, step_k::Int
    ) where {TS}
    tag = _eltype_tag(TS)
    n_sites = Int64(length(vec_host))
    return _atomic_write_file(path) do io
        write(io, _VEC_MAGIC[1], _VEC_MAGIC[2], _VEC_MAGIC[3], _VEC_MAGIC[4])
        write(io, _CKPT_FORMAT_VERSION)
        write(io, _CKPT_ENDIAN_MARKER)
        write(io, tag)
        write(io, Int64(step_k))
        write(io, n_sites)
        @inbounds for i in eachindex(vec_host)
            write(io, Int64(length(vec_host[i])))
        end
        @inbounds for i in eachindex(vec_host)
            write(io, vec_host[i])
        end
    end
end

@inline _rethrow_ckpt_read_error(err::EOFError, file_path::AbstractString) =
    throw(ArgumentError("Truncated checkpoint file: $file_path"))
@inline _rethrow_ckpt_read_error(err, ::AbstractString) = throw(err)

function _read_vec_header(io::IO, path::AbstractString, fsize::Int64)
    m1 = read(io, UInt8)
    m2 = read(io, UInt8)
    m3 = read(io, UInt8)
    m4 = read(io, UInt8)
    (m1, m2, m3, m4) == _VEC_MAGIC ||
        throw(ArgumentError("Invalid basis vector file magic in $path"))
    ver = read(io, UInt32)
    ver == _CKPT_FORMAT_VERSION ||
        throw(ArgumentError("Unsupported basis vector file version $ver in $path"))
    endian = read(io, UInt32)
    endian == _CKPT_ENDIAN_MARKER ||
        throw(ArgumentError("Endianness mismatch in basis vector file $path"))
    tag = read(io, UInt8)
    step_k = Int(read(io, Int64))
    n_sites_raw = read(io, Int64)
    rem_bytes = fsize - Int64(position(io))
    (n_sites_raw >= 0 && rem_bytes >= 0 && n_sites_raw <= fld(rem_bytes, Int64(sizeof(Int64)))) ||
        throw(ArgumentError("Invalid site count $n_sites_raw for remaining $rem_bytes bytes in $path"))
    n_sites = Int(n_sites_raw)
    lens = Vector{Int}(undef, n_sites)
    @inbounds for i in 1:n_sites
        l = Int(read(io, Int64))
        l >= 0 || throw(ArgumentError("Invalid negative tensor length $l at site $i in $path"))
        lens[i] = l
    end
    return tag, step_k, lens
end

function _validate_vec_file_header(
        path::AbstractString, ::Type{TS}, expected_step_k::Int, expected_lens::Vector{Int}
    ) where {TS}
    isfile(path) || throw(ArgumentError("Missing checkpoint vector file: $path"))
    expected_tag = _eltype_tag(TS)
    actual_size = Int64(filesize(path))
    expected_size = Int64(_expected_vec_file_bytes(TS, expected_lens))
    actual_size == expected_size || throw(
        ArgumentError("Corrupt or truncated vector file $path: size $actual_size != expected $expected_size")
    )
    try
        open(path, "r") do io
            tag, step_k, lens = _read_vec_header(io, path, actual_size)
            tag == expected_tag || throw(
                ArgumentError("Scalar type mismatch in $path: tag $tag != expected $expected_tag ($TS)")
            )
            step_k == expected_step_k || throw(
                ArgumentError("Step mismatch in $path: header step $step_k != expected $expected_step_k")
            )
            lens == expected_lens || throw(
                ArgumentError("Site tensor length mismatch in $path: $lens != $expected_lens")
            )
        end
    catch err
        _rethrow_ckpt_read_error(err, path)
    end
    return nothing
end

function _read_vec_file_into!(
        buf::Vector{Vector{TS}}, path::AbstractString, expected_step_k::Int
    ) where {TS}
    isfile(path) || throw(ArgumentError("Missing basis vector file: $path"))
    expected_tag = _eltype_tag(TS)
    fsize = Int64(filesize(path))
    try
        open(path, "r") do io
            tag, step_k, lens = _read_vec_header(io, path, fsize)
            tag == expected_tag || throw(
                ArgumentError("Scalar type mismatch in $path: tag $tag != expected $expected_tag ($TS)")
            )
            step_k == expected_step_k || throw(
                ArgumentError("Step mismatch in $path: header step $step_k != expected $expected_step_k")
            )
            length(lens) == length(buf) || throw(
                ArgumentError("Site count mismatch in $path: $(length(lens)) != $(length(buf))")
            )
            expected_size = Int64(_expected_vec_file_bytes(TS, lens))
            fsize == expected_size || throw(
                ArgumentError("Corrupt or truncated vector file $path: size $fsize != expected $expected_size")
            )
            @inbounds for i in eachindex(buf, lens)
                length(buf[i]) == lens[i] || throw(
                    ArgumentError("Site $i tensor length mismatch in $path: $(lens[i]) != $(length(buf[i]))")
                )
                read!(io, buf[i])
            end
        end
    catch err
        _rethrow_ckpt_read_error(err, path)
    end
    return buf
end

# Lightweight typed disk-backed basis store (`O(1)` host RAM regardless of `krylovdim`).
mutable struct _DiskBasisStore{TS}
    dir::String
    n_vecs::Int
    site_lengths::Vector{Int}
end

function _DiskBasisStore{TS}(dir::AbstractString, site_lengths::Vector{Int}; n_vecs::Int = 0) where {TS}
    return _DiskBasisStore{TS}(String(dir), n_vecs, copy(site_lengths))
end

Base.length(s::_DiskBasisStore) = s.n_vecs

function Base.push!(s::_DiskBasisStore{TS}, vec_host::Vector{Vector{TS}}) where {TS}
    length(vec_host) == length(s.site_lengths) || throw(
        DimensionMismatch("vector site count ($(length(vec_host))) != store site count ($(length(s.site_lengths)))")
    )
    @inbounds for i in eachindex(vec_host, s.site_lengths)
        length(vec_host[i]) == s.site_lengths[i] || throw(
            DimensionMismatch("vector site $i length ($(length(vec_host[i]))) != expected ($(s.site_lengths[i]))")
        )
    end
    k = s.n_vecs + 1
    _write_vec_file_atomic(_basis_vec_path(s.dir, k), vec_host, k)
    s.n_vecs = k
    return s
end

function _read_basis_into!(buf::Vector{Vector{TS}}, s::_DiskBasisStore{TS}, j::Int) where {TS}
    1 <= j <= s.n_vecs || throw(BoundsError(s, j))
    return _read_vec_file_into!(buf, _basis_vec_path(s.dir, j), j)
end

function _read_basis_alloc(s::_DiskBasisStore{TS}, j::Int) where {TS}
    1 <= j <= s.n_vecs || throw(BoundsError(s, j))
    buf = Vector{Vector{TS}}(undef, length(s.site_lengths))
    @inbounds for i in eachindex(s.site_lengths)
        buf[i] = Vector{TS}(undef, s.site_lengths[i])
    end
    return _read_basis_into!(buf, s, j)
end

# Multiple-dispatch bridge unifying in-RAM `Vector{Vector{Vector{TS}}}` and disk-backed `_DiskBasisStore{TS}`
# with zero `isa` checks and zero per-step host heap allocations on the disk path.
@inline function _basis_push_from_qp!(
        V_host::Vector{Vector{Vector{TS}}}, ::Nothing, qp::MPSKit.QP
    ) where {TS}
    push!(V_host, _offload_xs_to_host(qp))
    return nothing
end
@inline function _basis_push_from_qp!(
        store::_DiskBasisStore{TS}, host_buf::Vector{Vector{TS}}, qp::MPSKit.QP
    ) where {TS}
    _offload_xs_into_host!(host_buf, qp)
    push!(store, host_buf)
    return nothing
end

@inline function _basis_stage_to_qp!(
        q_dev::MPSKit.QP, V_host::Vector{Vector{Vector{TS}}}, ::Nothing, j::Int
    ) where {TS}
    return _stage_host_to_qp!(q_dev, V_host[j])
end
@inline function _basis_stage_to_qp!(
        q_dev::MPSKit.QP, store::_DiskBasisStore{TS}, host_buf::Vector{Vector{TS}}, j::Int
    ) where {TS}
    _read_basis_into!(host_buf, store, j)
    return _stage_host_to_qp!(q_dev, host_buf)
end

@inline _basis_vec_file(::Vector{Vector{Vector{TS}}}, ::Int) where {TS} = nothing
@inline _basis_vec_file(store::_DiskBasisStore, k::Int) = _basis_vec_path(store.dir, k)

function _materialize_basis_host(host_tpl, V_host::Vector{Vector{Vector{TS}}}) where {TS}
    return [_wrap_host_qp(host_tpl, bufs) for bufs in V_host]
end
function _materialize_basis_host(host_tpl, store::_DiskBasisStore{TS}) where {TS}
    k = length(store)
    first_qp = _wrap_host_qp(host_tpl, _read_basis_alloc(store, 1))
    basis = Vector{typeof(first_qp)}(undef, k)
    basis[1] = first_qp
    @inbounds for j in 2:k
        basis[j] = _wrap_host_qp(host_tpl, _read_basis_alloc(store, j))
    end
    return basis
end

# Write binary `lanczos_state.bin` atomically.
function _write_ckpt_state_atomic(
        path::AbstractString,
        ::Type{TS},
        v_promoted::Bool,
        orth_tag::UInt8,
        orth_eta::Float64,
        checkpoint_key::UInt64,
        site_lengths::Vector{Int},
        β::TR,
        total_b0::TR,
        expval::TC,
        αs::Vector{TR},
        βs::Vector{TR},
    ) where {TS, TR <: Real, TC <: Complex}
    k = length(αs)
    length(βs) == k || throw(ArgumentError("length(βs) ($(length(βs))) != length(αs) ($k)"))
    tag = _eltype_tag(TS)
    return _atomic_write_file(path) do io
        write(io, _STATE_MAGIC[1], _STATE_MAGIC[2], _STATE_MAGIC[3], _STATE_MAGIC[4])
        write(io, _CKPT_FORMAT_VERSION)
        write(io, _CKPT_ENDIAN_MARKER)
        write(io, tag)
        write(io, UInt8(v_promoted ? 1 : 0))
        write(io, orth_tag)
        write(io, Float64(orth_eta))
        write(io, checkpoint_key)
        write(io, Int64(length(site_lengths)))
        @inbounds for i in eachindex(site_lengths)
            write(io, Int64(site_lengths[i]))
        end
        write(io, Int64(k))
        write(io, β)
        write(io, total_b0)
        write(io, expval)
        write(io, αs)
        write(io, βs)
    end
end

function _read_ckpt_state_typed(
        io::IO, ::Type{TS}, k_raw::Int64, fsize::Int64, state_file::AbstractString
    ) where {TS}
    TR = real(TS)
    TC = complex(TR)
    rem_bytes = fsize - Int64(position(io))
    scalar_bytes = Int64(2 * sizeof(TR) + sizeof(TC))
    rem_after_scalars = rem_bytes - scalar_bytes
    (k_raw >= 1 && rem_after_scalars >= 0 && k_raw <= fld(rem_after_scalars, Int64(2 * sizeof(TR)))) ||
        throw(ArgumentError("Invalid checkpoint step count $k_raw for remaining $rem_bytes bytes in $state_file"))
    k = Int(k_raw)
    β = read(io, TR)
    total_b0 = read(io, TR)
    expval = read(io, TC)
    αs = Vector{TR}(undef, k)
    βs = Vector{TR}(undef, k)
    read!(io, αs)
    read!(io, βs)
    return k, β, total_b0, expval, αs, βs
end

function _save_step_checkpoint!(
        ckpt_dir::AbstractString,
        host_buf::Vector{Vector{TS}},
        w_dev::MPSKit.QP,
        site_lengths::Vector{Int},
        v_promoted::Bool,
        orth,
        checkpoint_key::UInt64,
        β::TR,
        total_b0::TR,
        expval::TC,
        αs::Vector{TR},
        βs::Vector{TR},
    ) where {TS, TR <: Real, TC <: Complex}
    k = length(αs)
    w_file = _w_step_path(ckpt_dir, k)
    state_file = _ckpt_state_path(ckpt_dir)
    _offload_xs_into_host!(host_buf, w_dev)
    # 1. Atomically write + fsync step-versioned residual `w_XXXX.bin`.
    _write_vec_file_atomic(w_file, host_buf, k)
    # 2. Atomically write + fsync `lanczos_state.bin` (commits `k -> w_XXXX.bin`).
    orth_tag, orth_eta = _orth_tag(orth)
    _write_ckpt_state_atomic(
        state_file, TS, v_promoted, orth_tag, orth_eta, checkpoint_key,
        site_lengths, β, total_b0, expval, αs, βs
    )
    # 3. Only after `lanczos_state.bin` is durably committed, best-effort prune older `w_*.bin`.
    _cleanup_stale_w_files(ckpt_dir, k)
    return w_file, state_file
end

"""
    save_lanczos_checkpoint(ckpt_dir::AbstractString, state; total_b0 = nothing, expval = nothing, orth = nothing, v_promoted = nothing, checkpoint_key = nothing)

Atomically write step-versioned `w_XXXX.bin` and `lanczos_state.bin` into `ckpt_dir` (local POSIX
filesystem only, not gcsfuse) from a Lanczos step state (such as the `NamedTuple` passed to
`on_step` or a custom `NamedTuple` containing `alphas`, `betas`, `beta`, and `w_dev` or `w_host`),
then prune older `w_*.bin` files.
"""
function save_lanczos_checkpoint(
        ckpt_dir::AbstractString,
        state;
        total_b0 = nothing,
        expval = nothing,
        orth = nothing,
        v_promoted = nothing,
        checkpoint_key::Union{Nothing, UInt64} = nothing,
    )
    _check_local_posix_dir(ckpt_dir, "checkpoint_dir")
    mkpath(ckpt_dir)
    st = pairs(state)
    αs_in = state.alphas
    βs_in = state.betas
    k = length(αs_in)
    k >= 1 || throw(ArgumentError("Cannot save checkpoint with empty alphas"))
    w_host_in = get(st, :w_host, nothing)
    w_dev_in = get(st, :w_dev, nothing)
    w_host = if !isnothing(w_host_in)
        w_host_in
    elseif !isnothing(w_dev_in)
        _offload_xs_to_host(w_dev_in)
    else
        throw(ArgumentError("save_lanczos_checkpoint requires `state.w_dev` or `state.w_host`"))
    end
    TS = eltype(eltype(w_host))
    TR = real(TS)
    TC = complex(TR)
    αs = Vector{TR}(αs_in)
    βs = Vector{TR}(βs_in)
    beta_in = get(st, :beta, nothing)
    β = isnothing(beta_in) ? βs[end] : TR(beta_in)
    if length(βs) == k - 1
        push!(βs, β)
    end
    b0_val = TR(!isnothing(total_b0) ? total_b0 : get(st, :total_b0, one(TR)))
    ev_val = TC(!isnothing(expval) ? expval : get(st, :expval, zero(TC)))
    orth_val = !isnothing(orth) ? orth : get(st, :orth, KrylovKit.ModifiedGramSchmidt2())
    v_prom_val = Bool(!isnothing(v_promoted) ? v_promoted : get(st, :v_promoted, false))
    key_val = UInt64(!isnothing(checkpoint_key) ? checkpoint_key : get(st, :checkpoint_key, UInt64(0)))
    site_lengths = Int[length(x) for x in w_host]

    w_file = _w_step_path(ckpt_dir, k)
    state_file = _ckpt_state_path(ckpt_dir)
    _write_vec_file_atomic(w_file, w_host, k)
    orth_tag, orth_eta = _orth_tag(orth_val)
    _write_ckpt_state_atomic(
        state_file, TS, v_prom_val, orth_tag, orth_eta, key_val,
        site_lengths, β, b0_val, ev_val, αs, βs
    )
    _cleanup_stale_w_files(ckpt_dir, k)
    return (; state_file, w_file, k)
end

"""
    load_lanczos_checkpoint(ckpt_dir::AbstractString; validate_vectors::Bool = true)

Load and validate a saved mid-Krylov Lanczos checkpoint from `ckpt_dir` (local POSIX filesystem
only, not gcsfuse). Throws `ArgumentError` if `lanczos_state.bin` is missing or corrupt, or (when
`validate_vectors = true`) if any of `v_0001.bin .. v_k.bin` or `w_XXXX.bin` (matching step `k`)
is missing, truncated, or has a mismatched header. Stale/future `w_*.bin` or `v_*.bin` files left
by an interrupted write are ignored.
"""
function load_lanczos_checkpoint(ckpt_dir::AbstractString; validate_vectors::Bool = true)
    _check_local_posix_dir(ckpt_dir, "checkpoint_dir"; warn_tmpfs = false)
    state_file = _ckpt_state_path(ckpt_dir)
    isfile(state_file) || throw(ArgumentError("Checkpoint state file not found: $state_file"))
    fsize = Int64(filesize(state_file))
    meta = try
        open(state_file, "r") do io
            m1 = read(io, UInt8)
            m2 = read(io, UInt8)
            m3 = read(io, UInt8)
            m4 = read(io, UInt8)
            (m1, m2, m3, m4) == _STATE_MAGIC ||
                throw(ArgumentError("Invalid checkpoint state magic in $state_file"))
            ver = read(io, UInt32)
            ver == _CKPT_FORMAT_VERSION ||
                throw(ArgumentError("Unsupported checkpoint state version $ver in $state_file"))
            endian = read(io, UInt32)
            endian == _CKPT_ENDIAN_MARKER ||
                throw(ArgumentError("Endianness mismatch in checkpoint state file $state_file"))
            tag = read(io, UInt8)
            TS = _tag_to_eltype(tag)
            v_promoted = read(io, UInt8) != UInt8(0)
            orth_tag = read(io, UInt8)
            orth_eta = read(io, Float64)
            checkpoint_key = read(io, UInt64)
            n_sites_raw = read(io, Int64)
            rem_bytes = fsize - Int64(position(io))
            (n_sites_raw >= 0 && rem_bytes >= 0 && n_sites_raw <= fld(rem_bytes, Int64(sizeof(Int64)))) ||
                throw(ArgumentError("Invalid site count $n_sites_raw for remaining $rem_bytes bytes in $state_file"))
            n_sites = Int(n_sites_raw)
            site_lengths = Vector{Int}(undef, n_sites)
            @inbounds for i in 1:n_sites
                l = Int(read(io, Int64))
                l >= 0 || throw(ArgumentError("Invalid negative site length $l in $state_file"))
                site_lengths[i] = l
            end
            k_raw = read(io, Int64)
            k, β, total_b0, expval, αs, βs = _read_ckpt_state_typed(io, TS, k_raw, fsize, state_file)
            eof(io) || throw(ArgumentError("Trailing garbage bytes in checkpoint state file $state_file"))
            βs[end] == β || throw(ArgumentError("Inconsistent β vs βs[end] in $state_file"))
            return (
                k = k,
                beta = β,
                alphas = αs,
                betas = βs,
                total_b0 = total_b0,
                expval = expval,
                orth_tag = orth_tag,
                orth_eta = orth_eta,
                checkpoint_key = checkpoint_key,
                eltype = TS,
                v_promoted = v_promoted,
                n_sites = n_sites,
                site_lengths = site_lengths,
            )
        end
    catch err
        _rethrow_ckpt_read_error(err, state_file)
    end

    v_files = [_basis_vec_path(ckpt_dir, j) for j in 1:(meta.k)]
    w_file = _w_step_path(ckpt_dir, meta.k)
    if validate_vectors
        for j in 1:(meta.k)
            _validate_vec_file_header(v_files[j], meta.eltype, j, meta.site_lengths)
        end
        _validate_vec_file_header(w_file, meta.eltype, meta.k, meta.site_lengths)
    end

    return (
        k = meta.k,
        beta = meta.beta,
        alphas = meta.alphas,
        betas = meta.betas,
        total_b0 = meta.total_b0,
        expval = meta.expval,
        orth_tag = meta.orth_tag,
        orth_eta = meta.orth_eta,
        checkpoint_key = meta.checkpoint_key,
        eltype = meta.eltype,
        v_promoted = meta.v_promoted,
        n_sites = meta.n_sites,
        site_lengths = meta.site_lengths,
        w_file = w_file,
        state_file = state_file,
        v_files = v_files,
    )
end

function _validate_v1_matches_phi(
        v1_path::AbstractString, ::Type{TS}, phi_norm::MPSKit.QP, site_lengths::Vector{Int}
    ) where {TS}
    TR = real(TS)
    v1_host = Vector{Vector{TS}}(undef, length(site_lengths))
    @inbounds for i in eachindex(site_lengths)
        v1_host[i] = Vector{TS}(undef, site_lengths[i])
    end
    _read_vec_file_into!(v1_host, v1_path, 1)
    phi_host = _offload_xs_to_host(phi_norm)
    max_abs_diff = zero(TR)
    norm2 = 0.0
    @inbounds for i in eachindex(v1_host, phi_host)
        vi = v1_host[i]
        pi = phi_host[i]
        for m in eachindex(vi, pi)
            p_val = convert(TS, pi[m])
            d = TR(abs(vi[m] - p_val))
            if d > max_abs_diff
                max_abs_diff = d
            end
            norm2 += Float64(abs2(p_val))
        end
    end
    v1_tol = TR(1000) * eps(TR) * max(one(TR), TR(sqrt(norm2)))
    max_abs_diff <= v1_tol || throw(
        ArgumentError(
            "Checkpoint initial vector v_0001.bin does not match phi0 " *
            "(max_abs_diff=$max_abs_diff > tol=$v1_tol)"
        )
    )
    return nothing
end

function _validate_checkpoint_compat(
        ckpt, phi_norm::MPSKit.QP, orth, total_b0::Real, expval::Number,
        checkpoint_key::UInt64 = UInt64(0),
    )
    ckpt.checkpoint_key == checkpoint_key || throw(
        ArgumentError("Checkpoint key $(ckpt.checkpoint_key) != requested $checkpoint_key")
    )
    T_in = scalartype(phi_norm)
    expected_TS = ckpt.v_promoted ? complex(T_in) : T_in
    if ckpt.v_promoted && !(T_in <: Real)
        throw(ArgumentError("Checkpoint has v_promoted=true, incompatible with non-real input phi0 ($T_in)"))
    end
    ckpt.eltype === expected_TS || throw(
        ArgumentError("Checkpoint eltype $(ckpt.eltype) != expected $expected_TS")
    )
    orth_tag, orth_eta = _orth_tag(orth)
    (ckpt.orth_tag == orth_tag && ckpt.orth_eta == orth_eta) || throw(
        ArgumentError("Checkpoint orthogonalizer (tag=$(ckpt.orth_tag), η=$(ckpt.orth_eta)) != requested (tag=$orth_tag, η=$orth_eta)")
    )
    lens = _qp_site_lengths(phi_norm)
    (ckpt.n_sites == length(lens) && ckpt.site_lengths == lens) || throw(
        ArgumentError("Checkpoint site lengths $(ckpt.site_lengths) != phi0 site lengths $lens")
    )
    TR = real(expected_TS)
    TC = complex(TR)
    tol_meta = TR(1000) * eps(TR)
    isapprox(TR(ckpt.total_b0), TR(total_b0); rtol = tol_meta, atol = tol_meta) || throw(
        ArgumentError("Checkpoint total_b0 ($(ckpt.total_b0)) != requested ($(TR(total_b0)))")
    )
    isapprox(TC(ckpt.expval), TC(expval); rtol = tol_meta, atol = tol_meta) || throw(
        ArgumentError("Checkpoint expval ($(ckpt.expval)) != requested ($(TC(expval)))")
    )
    _validate_v1_matches_phi(ckpt.v_files[1], expected_TS, phi_norm, lens)
    return nothing
end
