using SafeTestsets: @safetestset
using Suppressor: Suppressor

# check for filtered groups
# either via `--group=ALL` or through ENV["GROUP"]
const pat = r"(?:--group=)(\w+)"
arg_id = findfirst(contains(pat), ARGS)
const GROUP = uppercase(
    if isnothing(arg_id)
        arg = get(ENV, "GROUP", "ALL")
        # For some reason `ENV["GROUP"]` is set to `""`
        # when running via GitHub Actions, so handle that case:
        arg == "" ? "ALL" : arg
    else
        only(match(pat, ARGS[arg_id]).captures)
    end,
)

"match files of the form `test_*.jl`, but exclude `*setup*.jl`"
function istestfile(path)
    fn = basename(path)
    return endswith(fn, ".jl") && startswith(basename(fn), "test_") && !contains(fn, "setup")
end

const _CUDA_TEST_FILE = joinpath(@__DIR__, "cuda_offload_basis.jl")

function _cuda_tests_ready()
    if get(ENV, "MPSKITTASK_SKIP_GPU_TESTS", "") == "1"
        @info "Skipping GPU tests (MPSKITTASK_SKIP_GPU_TESTS=1)."
        return false
    end
    if Base.find_package("CUDA") === nothing || Base.find_package("Adapt") === nothing
        @info "Skipping GPU tests (CUDA/Adapt not available in active environment)."
        return false
    end
    return try
        cuda_mod = Base.eval(Main, :(import CUDA; CUDA))
        if Base.invokelatest(cuda_mod.functional)
            true
        else
            @info "Skipping GPU tests (CUDA.functional() == false)."
            false
        end
    catch err
        @info "Skipping GPU tests (CUDA probe failed)." exception = (err, catch_backtrace())
        false
    end
end

@time begin
    if GROUP in ("GPU", "CUDA")
        @assert Base.find_package("CUDA") !== nothing && Base.find_package("Adapt") !== nothing "GROUP=$GROUP requires CUDA and Adapt in the active environment."
        cuda_mod = Base.eval(Main, :(import CUDA; CUDA))
        @assert Base.invokelatest(cuda_mod.functional) "GROUP=$GROUP requires a functional CUDA device."
        @eval @safetestset $(basename(_CUDA_TEST_FILE)) begin
            include($_CUDA_TEST_FILE)
        end
    else
        # tests in groups based on folder structure
        for testgroup in filter(isdir, readdir(@__DIR__; join = true))
            if GROUP == "ALL" || GROUP == uppercase(basename(testgroup))
                for filename in filter(istestfile, readdir(testgroup; join = true))
                    @eval @safetestset $(basename(filename)) begin
                        include($filename)
                    end
                end
            end
        end

        # single files in top folder
        for file in filter(istestfile, readdir(@__DIR__; join = true))
            (basename(file) == basename(@__FILE__)) && continue # exclude this file to avoid infinite recursion
            @eval @safetestset $(basename(file)) begin
                include($file)
            end
        end

        if GROUP == "ALL" && _cuda_tests_ready()
            @eval @safetestset $(basename(_CUDA_TEST_FILE)) begin
                include($_CUDA_TEST_FILE)
            end
        end
    end
end
