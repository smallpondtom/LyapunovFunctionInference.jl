"""
Robustness of the levels to the number of ray-sampling directions: for the
selected estimate of every degree of every benchmark (read from data/<name>/),
the level of Algorithm 2 with n_u = 10^5 directions and seeds 0, 1, 2, and
with 10^6 directions. Redirect the output to data/direction_check.log.

Run from the repository root, after the example scripts (optionally naming
the examples to check):
    julia -t auto --project=scripts scripts/benchmark/direction_check.jl [name …]
"""

## Packages
using DelimitedFiles
using LinearAlgebra
using LyapunovFunctionInference
using Printf
using Random
const LFI = LyapunovFunctionInference

## Helper functions
include("models.jl")
include("integrator.jl")
include("utilities.jl")

DATADIR = joinpath(@__DIR__, "data")
read_settings(name) = Dict(String(k) => v for (k, v) in eachrow(readdlm(joinpath(DATADIR, name, "settings.csv"), ',')))

## Models and their polynomial operators (nothing for black-box rays)
MODELS = Dict(
    "quad2d" => s -> (quad2d(), quad2d_operators(), 2),
    "nonlin_pend" => s -> (nonlinear_pendulum(), nothing, 2),
    "lotka_volterra" => s -> (lotka_volterra(), lotka_volterra_operators(), 2),
    "sat_pend" => s -> (saturated_pendulum(b=s["b"], k=(s["k1"], s["k2"]), umax=s["umax"]), nothing, 2),
    "cubic3d" => s -> (cubic3d(), cubic3d_operators(), 3),
    "vanderpol" => s -> (vanderpol(s["mu"]), vanderpol_operators(s["mu"]), 2),
    "twomachine" => s -> (twomachine(s["delta"]), nothing, 2),
)

## Levels of the saved estimates
for name in (isempty(ARGS) ? sort(collect(keys(MODELS))) : ARGS)
    isdir(joinpath(DATADIR, name)) || continue
    s = read_settings(name)
    f, ops, n = MODELS[name](s)
    dynamics = scaled_dynamics(f, s["R"]; ops=ops)
    table, header = readdlm(joinpath(DATADIR, name, "summary.csv"), ','; header=true)
    for row in eachrow(table)
        d = Int(row[1])
        P = readdlm(joinpath(DATADIR, name, "gram_degree$(d).csv"), ',')
        for (nu, seed) in ((100_000, 0), (100_000, 1), (100_000, 2), (1_000_000, 0))
            t = @elapsed level = estimate_cstar(P, dynamics, n; nu=nu, seed=seed)
            @printf "%-15s degree %d  n_u = %7d seed %d: c* = %.6e (ĉ = %.6e, cap %.6e)  (%.1f s)\n" name d nu seed level.cstar level.chat level.cap t
            flush(stdout)
        end
    end
end
