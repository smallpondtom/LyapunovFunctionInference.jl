"""
How many ray-sampling directions does the SH23 study need? The level c* of
the selected LyapInf estimates of `lyapinf_rom.jl` and of the energy
reference V = ‖q‖²/(2R²) is re-estimated with Algorithm 2 for an increasing
number of directions n_u and for several seeds, on the domain B_R.

The check matters here because the directions along which the energy of the
r = 7 ROM stops decreasing occupy a small solid angle: with n_u = 1e5 one
seed finds them and another does not, in which case the energy is certified
on the whole ball although the wave packets at the threshold, which grow into
the pattern, lie inside it. The certified packet amplitude of each function
(data/threshold_amplitudes.csv) is a deterministic check of the same kind:
it must stay below the threshold of the ROM.

Redirect the output to data/direction_check.log to keep it next to the results.

Run from the repository root, after `lyapinf_rom.jl`:
    julia --project=scripts scripts/swifthohenberg/direction_check.jl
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
include(joinpath(@__DIR__, "..", "utilities", "lyapinf_highdim.jl"))

DATADIR = joinpath(@__DIR__, "data")

## Settings (as in lyapinf_rom.jl)
R = 3.5; RS = (3, 5, 7); nref = 20
counts = (100_000, 1_000_000, 10_000_000)
seeds = (0, 1, 2)

## Levels against the number of directions
for r in RS
    op = load_rom(DATADIR, r)
    fR = scaled_dynamics(LFI.PolynomialDynamics([op.A, op.A2u, op.A3u]), R)
    functions = [("energy", Matrix(0.5I, r, r));
                 [("degree $(d)", Matrix{Float64}(readdlm(joinpath(DATADIR, "gram_r$(r)_degree$(d).csv"), ','))) for d in (2, 4)]]
    for (name, P) in functions
        for nu in counts, seed in (nu == counts[1] ? seeds : seeds[1:1])
            t = @elapsed level = estimate_cstar(P, fR, r; nu, nref, seed)
            ball = size(P, 1) == r ? R * sqrt(level.cstar / eigmax(Symmetric(P))) : NaN
            @printf "r = %d %-9s n_u = %8d seed %d: c* = %.4e (ĉ = %.4e, cap %.4e), t̂ = %.3f, ball = %.3f, η = %.1e (%.0f s)\n" r name nu seed level.cstar level.chat level.cap norm(level.xhat) ball level.eta t
            flush(stdout)
        end
    end
end
