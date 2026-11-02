"""
Spectral decay figure of the SH23 OpInf experiment, drawn from the files
that `opinf_rom.jl` saves in data/ (singular values of the snapshot matrix and
the relative state errors of the ROMs over the reduced dimension), so that the
plot can be changed without rebuilding the models.

Run from the repository root, after `opinf_rom.jl`:
    julia --project=scripts scripts/swifthohenberg/plot_opinf_rom.jl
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
rmax = 7                                       # largest reduced dimension shown in the error panel (OpInf overfits beyond r = 7)
keep = Int.(column("r")) .<= rmax
rs = Int.(column("r"))[keep]
err = Dict("projection" => column("projection")[keep], "intrusive test" => column("intrusive_test")[keep],
           "OpInf train" => column("opinf_train")[keep], "OpInf test" => column("opinf_test")[keep])

## Spectral decay and state errors
fig = plot_spectral_decay(S, rs, err; rmark=rmax)
save(joinpath(PLOTDIR, "spectral_decay.png"), fig; px_per_unit=3)
save(joinpath(PLOTDIR, "spectral_decay.pdf"), fig)
