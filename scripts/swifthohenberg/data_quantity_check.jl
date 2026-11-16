"""
How does the estimate for the OpInf ROM of dimension r = 7 depend on the
sample size? For each degree, the LyapInf solve that `lyapinf_rom.jl`
selected (data radius ρ and γ, read from data/summary_r7.csv) is repeated
with M = 25, 50, 100 and 200 initial conditions on ∂B_{ρR} (M = 100 is the
setting of `lyapinf_rom.jl`; the initial conditions of each M are drawn with
the same seed). The γ window moves slightly with the data, so γ is taken at
the same relative position in the window of each data set as the selected γ
in the window of M = 100. The weighted auxiliary function and the number of
ray-sampling directions are those of `lyapinf_rom.jl`. Every solve is saved
as a row of data/data_quantity_check.csv (level c* = min(ĉ, cap), witness
radius ‖x̂‖ on the unit ball, covered fraction) and its Gram matrix in
data/data_quantity_grams/, so that the levels can be recomputed without
solving again. The output of the run reported in the paper is
data/data_quantity_check.log. The earlier run with M = 100, 300 and 1000 is
kept in scripts/__old__/11-11-2026/data_quantity_check_M100_300_1000/.

Run from the repository root, after `lyapinf_rom.jl`:
    julia --project=scripts scripts/swifthohenberg/data_quantity_check.jl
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
r = 7; R = 3.5; ε = 1e-3; tf = 60.0; dt_rom = 0.01; DS = 10; τconv = 0.1; seed = 1
nu = 1_000_000
WEIGHT = :symmetric
NUM_ICS = (25, 50, 100, 200)    # sample sizes M
op = load_rom(DATADIR, r); f = rom_rhs(op)
fR = scaled_dynamics(LFI.PolynomialDynamics([op.A, op.A2u, op.A3u]), R)
directions = uniform_sphere(r, 2000; rng=MersenneTwister(seed))
summary, header = readdlm(joinpath(DATADIR, "summary_r$(r).csv"), ','; header=true)
column(name) = summary[:, findfirst(==(name), vec(header))]

"Scaled training data of the ROM from `num_ic` trajectories started on ∂B_{ρR}."
function rom_data(ρ, num_ic)
    ICs = eachcol(ρ * R .* uniform_sphere(r, num_ic; rng=MersenneTwister(seed)))
    kept = filter(X -> norm(X[:, end]) <= τconv, [rk4(f, collect(x0); tf=tf, dt=dt_rom)[:, 1:DS:end] for x0 in ICs])
    X = reduce(hcat, [Xk[:, vec(sum(abs2, Xk, dims=1)) .<= (ρ * R)^2] for Xk in kept])
    return X ./ R, reduce(hcat, f.(eachcol(X))) ./ R, length(kept)
end

## Table of results, written row by row
CSVPATH = joinpath(DATADIR, "data_quantity_check.csv")
open(CSVPATH, "w") do io
    println(io, "degree,data_radius,window_position,num_ic,kept,N,gamma_lo,gamma_hi,gamma,gap,seconds,cstar,chat,cap,witness_radius,fraction")
end

## Solves with an increasing number of trajectories, at the selected (ρ, γ) of each degree
for (order, ρ, γsel) in zip(Int.(column("degree")), column("data_radius"), column("gamma"))
    Xs, Xdots, _ = rom_data(ρ, 100)
    _, lo, hi = gamma_window(Xs, Xdots; ε, W=auxiliary_weight(Xs, Xdots, WEIGHT))
    position = log(γsel / lo) / log(hi / lo)
    @printf "\ndegree %d: selected ρ = %.2f, γ = %.4e at relative position %.3f of the window\n" order ρ γsel position
    for num_ic in NUM_ICS
        Xs, Xdots, nkept = rom_data(ρ, num_ic)
        W = auxiliary_weight(Xs, Xdots, WEIGHT)
        P_L, γlo, γhi = gamma_window(Xs, Xdots; ε, W)
        γ = γlo * (γhi / γlo)^position
        t = @elapsed P, info = lyapinf(Xs, Xdots, order, γ, P_L; ε, W, relative_tolerances=false, manopt_max_iter=300)
        level = estimate_cstar(P, fR, r; nu, seed)
        fraction = volume_fraction(P, level.cstar, directions)
        @printf "  num_ic = %4d (kept %4d, N = %6d), γ = %.4e: gap %.1e, %.0f s, c* = %.4e (ĉ = %.4e, cap %.4e), ‖x̂‖ = %.3f, fraction = %.3e\n" num_ic nkept size(Xs, 2) γ info.gap t level.cstar level.chat level.cap norm(level.xhat) fraction
        flush(stdout)
        writedlm(joinpath(GRAMDIR, "gram_M$(num_ic)_degree$(order).csv"), P, ',')
        open(CSVPATH, "a") do io
            println(io, join((order, ρ, position, num_ic, nkept, size(Xs, 2), γlo, γhi, γ, info.gap, t, level.cstar, level.chat, level.cap, norm(level.xhat), fraction), ','))
        end
    end
end
