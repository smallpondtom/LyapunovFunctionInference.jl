"""
Does the estimate for the OpInf ROM of dimension r = 7 improve with more
training trajectories? For each degree, the LyapInf solve that
`lyapinf_rom.jl` selected (data radius ρ and γ, read from data/summary_r7.csv)
is repeated with M = 100, 300 and 1000 initial conditions on ∂B_{ρR}. The γ
window moves slightly with the data, so γ is taken at the same relative
position in the window of each data set as the selected γ in the window of
M = 100. The weighted auxiliary function and the number of ray-sampling
directions are those of `lyapinf_rom.jl`. The level, the radius of the first
failure of the decrease condition, and the covered fraction are printed.
Redirect the output to data/data_quantity_check.log to keep it next to the
results.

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

## Settings (as in lyapinf_rom.jl)
r = 7; R = 3.5; ε = 1e-3; tf = 60.0; dt_rom = 0.01; DS = 10; τconv = 0.1; seed = 1
nu = 1_000_000
WEIGHT = :symmetric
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

## Solves with an increasing number of trajectories, at the selected (ρ, γ) of each degree
for (order, ρ, γsel) in zip(Int.(column("degree")), column("data_radius"), column("gamma"))
    Xs, Xdots, _ = rom_data(ρ, 100)
    _, lo, hi = gamma_window(Xs, Xdots; ε, W=auxiliary_weight(Xs, Xdots, WEIGHT))
    position = log(γsel / lo) / log(hi / lo)
    @printf "\ndegree %d: selected ρ = %.2f, γ = %.4e at relative position %.3f of the window\n" order ρ γsel position
    for num_ic in (100, 300, 1000)
        Xs, Xdots, nkept = rom_data(ρ, num_ic)
        W = auxiliary_weight(Xs, Xdots, WEIGHT)
        P_L, γlo, γhi = gamma_window(Xs, Xdots; ε, W)
        γ = γlo * (γhi / γlo)^position
        t = @elapsed P, info = lyapinf(Xs, Xdots, order, γ, P_L; ε, W, relative_tolerances=false, manopt_max_iter=300)
        level = estimate_cstar(P, fR, r; nu, seed)
        @printf "  num_ic = %4d (kept %4d, N = %6d), γ = %.4e: gap %.1e, %.0f s, c* = %.4e (ĉ = %.4e, cap %.4e), t̂ = %.3f, fraction = %.3e\n" num_ic nkept size(Xs, 2) γ info.gap t level.cstar level.chat level.cap norm(level.xhat) volume_fraction(P, level.cstar, directions)
        flush(stdout)
    end
end
