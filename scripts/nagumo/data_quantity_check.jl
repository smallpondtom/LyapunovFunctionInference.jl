"""
How does the estimate for the OpInf ROM of dimension r = 9 depend on the
sample size? The quadratic and quartic LyapInf solves of `lyapinf_rom.jl` are
repeated at the five lowest γ of the window with M = 25, 50, 100 and 200
initial conditions on ∂B_R (M = 100 is the setting of `lyapinf_rom.jl`; the
initial conditions of each M are drawn with the same seed). The weighted
auxiliary function and the number of ray-sampling directions are those of
`lyapinf_rom.jl`. Every solve is saved as a row of
data/data_quantity_check.csv (level c* = min(ĉ, cap), witness radius ‖x̂‖ on
the unit ball, covered fraction) and its Gram matrix in
data/data_quantity_grams/, so that the levels can be recomputed without
solving again. A sample size for which the symmetric part of the least-squares
linear model is not negative definite, so that the weight W is not positive
definite, is recorded as a row of NaN. The output of the run reported in the paper is
data/data_quantity_check.log. The earlier run with M = 100, 300 and 1000 is
kept in scripts/__old__/11-11-2026/data_quantity_check_M100_300_1000/.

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
GRAMDIR = mkpath(joinpath(DATADIR, "data_quantity_grams"))

## Settings (as in lyapinf_rom.jl)
r = 9; R = 5.0; ε = 1e-3; tf = 40.0; dt_rom = 0.01; DS = 10; τconv = 0.1; seed = 1; nu = 1_000_000
WEIGHT = :symmetric
NUM_ICS = (25, 50, 100, 200)    # sample sizes M
NGAMMA = 5      # lowest γ of the window tried; the weighted quartic estimate of M = 100 peaks at the fourth
op = load_rom(DATADIR, r); f = rom_rhs(op)
fR = scaled_dynamics(LFI.PolynomialDynamics([op.A, op.A2u, op.A3u]), R)
directions = uniform_sphere(r, 2000; rng=MersenneTwister(seed))

## Table of results, written row by row
CSVPATH = joinpath(DATADIR, "data_quantity_check.csv")
open(CSVPATH, "w") do io
    println(io, "num_ic,kept,N,gamma_lo,gamma_hi,degree,gamma_index,gamma,gap,seconds,cstar,chat,cap,witness_radius,fraction")
end

## Solves with an increasing number of trajectories
for num_ic in NUM_ICS
    ICs = eachcol(R .* uniform_sphere(r, num_ic; rng=MersenneTwister(seed)))
    kept = filter(X -> norm(X[:, end]) <= τconv, [rk4(f, collect(x0); tf=tf, dt=dt_rom)[:, 1:DS:end] for x0 in ICs])
    X = reduce(hcat, [Xk[:, vec(sum(abs2, Xk, dims=1)) .<= R^2] for Xk in kept]); Xdot = reduce(hcat, f.(eachcol(X)))
    Xs, Xdots = X ./ R, Xdot ./ R
    ## The weight needs a least-squares linear model with a negative definite symmetric part; too few data can violate this
    Â = Xdots / Xs; λsym = eigmax(Symmetric(Â + Â'))
    if λsym >= 0
        @printf "\nnum_ic = %d: kept %d, N = %d, no estimate: λmax(Â + Â') = %.3e ≥ 0, so the weight W is not positive definite\n" num_ic length(kept) size(X, 2) λsym
        open(CSVPATH, "a") do io
            println(io, join((num_ic, length(kept), size(X, 2), fill(NaN, 12)...), ','))
        end
        continue
    end
    W = auxiliary_weight(Xs, Xdots, WEIGHT)
    P_L, γlo, γhi = gamma_window(Xs, Xdots; ε=ε, W=W)
    @printf "\nnum_ic = %d: kept %d, N = %d, γ window [%.3e, %.3e]\n" num_ic length(kept) size(X, 2) γlo γhi
    for order in (2, 4), (k, γ) in enumerate(exp10.(range(log10(γlo), log10(γhi), length=10))[1:NGAMMA])
        t = @elapsed P, info = lyapinf(Xs, Xdots, order, γ, P_L; ε=ε, W=W, relative_tolerances=false, manopt_max_iter=300)
        level = estimate_cstar(P, fR, r; nu, seed)
        fraction = volume_fraction(P, level.cstar, directions)
        @printf "  degree %d, γ = %.4e: gap %.1e, %.0f s, c* = %.4e (ĉ = %.4e, cap %.4e), ‖x̂‖ = %.3f, fraction = %.3e\n" order γ info.gap t level.cstar level.chat level.cap norm(level.xhat) fraction
        flush(stdout)
        writedlm(joinpath(GRAMDIR, "gram_M$(num_ic)_degree$(order)_gamma$(k).csv"), P, ',')
        open(CSVPATH, "a") do io
            println(io, join((num_ic, length(kept), size(X, 2), γlo, γhi, order, k, γ, info.gap, t, level.cstar, level.chat, level.cap, norm(level.xhat), fraction), ','))
        end
    end
end
