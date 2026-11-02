"""
Test trajectories behind the flow-field figures of the SH23 OpInf ROM: the
first decaying and the first escaping trajectory of the test set of
`opinf_rom.jl` (same initial conditions, seed 3), simulated with the FOM and
with the saved OpInf ROM of dimension r = 7 started from the projected
initial condition.

The fields are saved every `stride`-th time step to
data/flowfields/{fom,rom}_r<r>_<tag>.csv (space along rows, time along
columns) with the grids in x.csv and t_r<r>_<tag>.csv, so that
`plot_flowfields.jl` can draw them without simulating.

Run from the repository root, after `opinf_rom.jl`:
    julia --project=scripts scripts/swifthohenberg/flowfield_trajectories.jl
"""

## Packages
using DelimitedFiles
using LinearAlgebra
using Random

## Helper functions
include("utilities.jl")

DATADIR = joinpath(@__DIR__, "data")
FFDIR = joinpath(DATADIR, "flowfields"); mkpath(FFDIR)

## Settings (as in opinf_rom.jl)
Ω = (0.0, 4π); T = (0.0, 60.0); Nx = 2^6; dt = 1e-2; r_sh = -0.2; b = 1.8
r = 7           # reduced dimension of the ROM
stride = 10     # time steps between saved snapshots (Δt = 0.1)

## Models
fom = SwiftHohenbergFOM(; Ω, T, Nx, dt, r=r_sh, b)
x, t = fom.model.xspan, fom.model.tspan
Vr = Matrix{Float64}(readdlm(joinpath(DATADIR, "pod_basis.csv"), ','))[:, 1:r]
op = load_rom(DATADIR, r)

## Test trajectories
ics_test = random_ICs(fom; npackets=10, nfourier=4, seed=3)
Us_test = [simulate(fom, u0) for u0 in ics_test]
writedlm(joinpath(FFDIR, "x.csv"), collect(x), ',')
for (i, tag) in ((findfirst(U -> !escaped(U), Us_test), "decay"), (findfirst(escaped, Us_test), "escape"))
    isnothing(i) && continue
    U = Us_test[i]
    Q, ok = integrate_rom(op.A, polynomial_nl(op), Vr' * U[:, 1], t)
    ok || (@warn "ROM r = $r blew up on test trajectory $i"; continue)
    idx = 1:stride:length(t)
    writedlm(joinpath(FFDIR, "t_r$(r)_$(tag).csv"), collect(t[idx]), ',')
    writedlm(joinpath(FFDIR, "fom_r$(r)_$(tag).csv"), U[:, idx], ',')
    writedlm(joinpath(FFDIR, "rom_r$(r)_$(tag).csv"), (Vr * Q)[:, idx], ',')
    @info "r = $r, test trajectory $i ($tag): relative error $(round(rel_error(U, Vr * Q), sigdigits=3))"
end
