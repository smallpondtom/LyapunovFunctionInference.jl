"""
Spectral decay figure of the Nagumo OpInf experiment, drawn from the files
that `opinf_rom.jl` saves in data/ (singular values of the snapshot matrix and
the relative state errors of the ROMs over the reduced dimension), so that the
plot can be changed without rebuilding the models.

Run from the repository root, after `opinf_rom.jl`:
    julia --project=scripts scripts/nagumo/plot_opinf_rom.jl
"""

## Packages
using CairoMakie
using DelimitedFiles

## Helper functions
include("utilities.jl")

PLOTDIR = joinpath(@__DIR__, "plots"); mkpath(PLOTDIR)
DATADIR = joinpath(@__DIR__, "data")

## Saved data
S = vec(readdlm(joinpath(DATADIR, "singular_values.csv"), ','))
M, header = readdlm(joinpath(DATADIR, "state_errors.csv"), ','; header=true)
column(name) = M[:, findfirst(==(name), vec(header))]
rs = Int.(column("r"))
err = Dict("projection" => column("projection"), "intrusive test" => column("intrusive_test"),
           "OpInf train" => column("opinf_train"), "OpInf test" => column("opinf_test"))

## Spectral decay and state errors
fig = plot_spectral_decay(S, rs, err; rmark=9)
save(joinpath(PLOTDIR, "spectral_decay.png"), fig; px_per_unit=3)
save(joinpath(PLOTDIR, "spectral_decay.pdf"), fig)
