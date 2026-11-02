"""
Does the estimate for the OpInf ROM of dimension r = 9 improve with more
training trajectories? The quadratic and quartic LyapInf solves of
`lyapinf_rom.jl` are repeated at the five lowest γ of the window with
M = 100, 300 and 1000 initial conditions on ∂B_R, and the level, the radius
of the first failure of the decrease condition and the covered fraction are
printed. The weighted auxiliary function and the number of ray-sampling
directions are those of `lyapinf_rom.jl`. The output of the run reported in
the paper is data/data_quantity_check.log (with W = I and 1e5 directions it
is kept in data/weight_identity/).

Run from the repository root, after `opinf_rom.jl`:
    julia --project=scripts scripts/nagumo/data_quantity_check.jl
"""

## Packages
using DelimitedFiles
using LinearAlgebra
using LyapunovFunctionInference
using MatrixEquations: lyapc
using Printf
using Random
const LFI = LyapunovFunctionInference

## Helper functions
include("utilities.jl")
include(joinpath(@__DIR__, "..", "benchmark", "integrator.jl"))
include(joinpath(@__DIR__, "..", "utilities", "lyapinf_highdim.jl"))

DATADIR = joinpath(@__DIR__, "data")

## Settings (as in lyapinf_rom.jl)
r = 9; R = 5.0; ε = 1e-3; tf = 40.0; dt_rom = 0.01; DS = 10; τconv = 0.1; seed = 1; nu = 1_000_000
WEIGHT = :symmetric
NGAMMA = 5      # lowest γ of the window tried; the weighted quartic estimate of M = 100 peaks at the fourth
op = load_rom(DATADIR, r); f = rom_rhs(op)
fR = scaled_dynamics(LFI.PolynomialDynamics([op.A, op.A2u, op.A3u]), R)
directions = uniform_sphere(r, 2000; rng=MersenneTwister(seed))

## Solves with an increasing number of trajectories
for num_ic in (100, 300, 1000)
    ICs = eachcol(R .* uniform_sphere(r, num_ic; rng=MersenneTwister(seed)))
    kept = filter(X -> norm(X[:, end]) <= τconv, [rk4(f, collect(x0); tf=tf, dt=dt_rom)[:, 1:DS:end] for x0 in ICs])
    X = reduce(hcat, [Xk[:, vec(sum(abs2, Xk, dims=1)) .<= R^2] for Xk in kept]); Xdot = reduce(hcat, f.(eachcol(X)))
    Xs, Xdots = X ./ R, Xdot ./ R
    W = auxiliary_weight(Xs, Xdots, WEIGHT)
    P_L, γlo, γhi = gamma_window(Xs, Xdots; ε=ε, W=W)
    @printf "\nnum_ic = %d: kept %d, N = %d, γ window [%.3e, %.3e]\n" num_ic length(kept) size(X, 2) γlo γhi
    for order in (2, 4), γ in exp10.(range(log10(γlo), log10(γhi), length=10))[1:NGAMMA]
        t = @elapsed P, info = lyapinf(Xs, Xdots, order, γ, P_L; ε=ε, W=W, relative_tolerances=false, manopt_max_iter=300)
        level = estimate_cstar(P, fR, r; nu, seed)
        @printf "  degree %d, γ = %.4e: gap %.1e, %.0f s, c* = %.4e (ĉ = %.4e, cap %.4e), t̂ = %.3f, fraction = %.3e\n" order γ info.gap t level.cstar level.chat level.cap norm(level.xhat) volume_fraction(P, level.cstar, directions)
        flush(stdout)
    end
end
