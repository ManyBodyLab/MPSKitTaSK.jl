"""
Tangent-space Krylov (TaSK) spectral functions of finite matrix product states, built on MPSKit.jl
(arXiv:2510.07279).
"""
module MPSKitTaSK

using LinearAlgebra
using TensorKit
using KrylovKit
using MPSKit
using VectorInterface
using MPSKit: @plansor
using MPSKit.IterativeLoggers: IterLog, loginit!, logiter!, logfinish!, with_verbosity,
    @log_initialization, @log_iteration, @log_convergence
import MPSKit.MatrixAlgebraKit as MAK
using PrecompileTools: @setup_workload, @compile_workload
using Random: MersenneTwister

export TaSK, TaSKResult
export project_tangent, project_tangent!
export task_lanczos, task_spectrum, task_time_evolve, tdvp_correlator, tdvp_structure_factor
export save_lanczos_checkpoint, load_lanczos_checkpoint
export dynamical_structure_factor, dynamical_correlator, evaluate_correlator
export gaussian_broadening, lorentzian_broadening, cfe_broadening, spectral_moments
export broaden, spectral_map, correlator_spectrum
export tangent_variance_2site
export LocalMPO, local_mpo, spin_vector_operator, spin_exchange_operator
export plot_spectral_function

include("TaSK/compat.jl")
include("TaSK/checkpoint.jl")
include("TaSK/algorithm.jl")
include("TaSK/local_operators.jl")
include("TaSK/projection.jl")
include("spectral_functions/broadening.jl")
include("TaSK/task_spectrum.jl")
include("TaSK/time_evolution.jl")
include("TaSK/tangent_variance.jl")

"""
    plot_spectral_function(res_dsf; title = "Dynamical Structure Factor", clims = nothing)
    plot_spectral_function(res::TaSKResult; ω_grid = nothing, broadening = :gaussian, σ = 0.05, n_cfe = 2)
    plot_spectral_function(results::AbstractVector{<:TaSKResult}, ks = 1:length(results); ω_grid = nothing, broadening = :gaussian, σ = 0.05, n_cfe = 2, logscale = false)
    plot_spectral_function(S::AbstractMatrix, ks, ω_grid; logscale = false)

Heatmap of the dynamical structure factor returned by [`dynamical_structure_factor`](@ref),
overlaid with the peak positions; or the spectral function of a single TaSK result, or a heatmap of
several (e.g. one per momentum `ks`, in units of π, shown on `xlims = (0, 2)`). With `broadening = nothing` the bare poles are shown instead,
coloured by their weight; `logscale = true` colours by its logarithm (floored 10 decades below the maximum).
A precomputed `S[ω, k]` (e.g. from [`tdvp_structure_factor`](@ref)) is plotted as a heatmap directly.
Requires `Plots.jl` to be loaded.
"""
function plot_spectral_function end

@setup_workload begin
    rng = MersenneTwister(0)
    P = U1Space(0 => 1, 1 => 1)
    D = U1Space(0 => 1, 1 => 2, 2 => 1)
    R = U1Space(2 => 1)
    pairs_nnn = ((1, 2), (2, 3), (3, 4), (1, 3), (2, 4), (1, 4))
    h2_c = randn(rng, ComplexF64, P ⊗ P ← P ⊗ P)
    h2_c = (h2_c + h2_c') / 2
    H_c = FiniteMPOHamiltonian(fill(P, 4), p => h2_c for p in pairs_nnn)
    psi_c = FiniteMPS((dims...) -> randn(rng, dims...), ComplexF64, 4, P, D; right = R)
    normalize!(psi_c)
    Z_op = randn(rng, ComplexF64, P ← P)
    Z_mpo = LocalMPO(local_mpo(Z_op))
    H2_mpo = LocalMPO(local_mpo(h2_c))
    W_ch = ones(ComplexF64, oneunit(P) ⊗ P ← P ⊗ U1Space(1 => 1))
    O_ch = LocalMPO([W_ch])
    amps_1 = ComplexF64[1.0 + 0.1im, 0.5, 0.25, 0.1]
    envs_c = MPSKit.environments(psi_c, H_c, psi_c; storage = MPSKit.MemoryStorage())
    alg = TaSK(; krylovdim = 3, tol = 1.0e-6, verbosity = 0)
    old_sched = MPSKit.Defaults.scheduler[]
    MPSKit.Defaults.set_scheduler!(MPSKit.DynamicScheduler())
    try
        @compile_workload begin
            project_tangent(Z_op, 1, psi_c)
            project_tangent(H2_mpo, 1, psi_c)
            qp_c0 = MPSKit.LeftGaugedQP(zero, psi_c, psi_c; sector = U1Irrep(0))
            project_tangent!(qp_c0, fill(Z_mpo, 4), psi_c; amplitudes = amps_1)
            qp_c1 = MPSKit.LeftGaugedQP(zero, psi_c, psi_c; sector = U1Irrep(1))
            project_tangent!(qp_c1, fill(O_ch, 4), psi_c; amplitudes = amps_1)
            task_spectrum(H_c, Z_mpo, psi_c, alg; envs = envs_c, amplitudes = amps_1, store_basis = false)
        end
    finally
        MPSKit.Defaults.set_scheduler!(old_sched)
    end
end

end
