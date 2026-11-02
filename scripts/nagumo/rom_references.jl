"""
Recomputes the ROM references of `lyapinf_rom.jl` with the convergence horizon
tf_ref = 400 instead of the training horizon t = 40, without rerunning LyapInf:
the true stability region of each ROM on the (q₁, q₂) plane and the threshold
amplitudes A*(w) of the ROMs. It rewrites data/plane_truth_rom_r<r>.csv, the
rom_r<r> columns of data/threshold_amplitudes.csv, and adds tf_ref to
data/settings.csv; a fresh run of `lyapinf_rom.jl` produces the same files.

Near the boundary of the region of r = 2 the trajectories converge slowly, and
with t = 40 about 300 nodes of the (q₁, q₂) grid were marked as not converging,
some of them inside the quartic estimate. The previous references are kept in
scripts/__old__/11-02-2026/nagumo_rom_references_tf40/.

Run from the repository root, after `lyapinf_rom.jl`:
    julia -t auto --project=scripts scripts/nagumo/rom_references.jl
"""

## Packages
using DelimitedFiles
using LinearAlgebra

## Helper functions
include("utilities.jl")
include(joinpath(@__DIR__, "..", "benchmark", "integrator.jl"))
include(joinpath(@__DIR__, "..", "utilities", "lyapinf_highdim.jl"))

DATADIR = joinpath(@__DIR__, "data")

## Settings (as in lyapinf_rom.jl)
Ω = (0.0, 20.0); T = (0.0, 40.0); Nx = 2^7; dt = 1e-2; ν = 1.0; a = 0.3
RS = (2, 5, 9)
settings_rows = readdlm(joinpath(DATADIR, "settings.csv"), ',')
settings = Dict(String(row[1]) => row[2] for row in eachrow(settings_rows))
R = settings["R"]
plane = (Int(settings["plane_1"]), Int(settings["plane_2"]))
dt_rom = 0.01
τconv = 0.1
tf_ref = 400.0

## Models
fom = NagumoFOM(; Ω, T, Nx, dt, ν, a)
x = fom.model.xspan
xc = 0.5 * (Ω[1] + Ω[2])
V = Matrix{Float64}(readdlm(joinpath(DATADIR, "pod_basis.csv"), ','))
roms = Dict(r => load_rom(DATADIR, r) for r in RS)
rom_converges(f) = q0 -> converges(f, q0; tf=tf_ref, dt=dt_rom, τconv=τconv)

## Stability regions of the ROMs on the (q₁, q₂) plane
grid = vec(readdlm(joinpath(DATADIR, "plane_grid.csv"), ','))
for r in RS
    test = rom_converges(rom_rhs(roms[r]))
    embed = plane_embedding(plane, r)
    mask = falses(length(grid), length(grid))
    Threads.@threads for I in collect(CartesianIndices(mask))
        mask[I] = test(embed(grid[I[1]], grid[I[2]]))
    end
    old = readdlm(joinpath(DATADIR, "plane_truth_rom_r$(r).csv"), ',') .== 1
    writedlm(joinpath(DATADIR, "plane_truth_rom_r$(r).csv"), Int.(mask), ',')
    @info "r = $r plane $(plane): $(count(mask)) of $(length(mask)) nodes converge ($(count(mask .& .!old)) gained, $(count(old .& .!mask)) lost against t = 40)"
end

## Threshold amplitudes of the ROMs
"Threshold amplitude of the bumps of width w for the ROM of dimension r, by bisection (as in lyapinf_rom.jl)."
function rom_threshold(r, w; lo=0.0, hi=2.0, iters=12)
    Vr = V[:, 1:r]
    test = rom_converges(rom_rhs(roms[r]))
    for _ in 1:iters
        mid = 0.5 * (lo + hi)
        test(Vr' * gaussian_bump(x, mid, w, xc)) ? (lo = mid) : (hi = mid)
    end
    return 0.5 * (lo + hi)
end

path = joinpath(DATADIR, "threshold_amplitudes.csv")
table, header = readdlm(path, ','; header=true)
for r in RS
    col = findfirst(==("rom_r$(r)"), vec(header))
    new = [rom_threshold(r, w) for w in table[:, 1]]
    @info "r = $r threshold amplitudes" old = table[:, col] new = new
    table[:, col] = new
end
open(path, "w") do io
    println(io, join(header, ","))
    foreach(row -> println(io, join(row, ",")), eachrow(table))
end

## Settings
if !haskey(settings, "tf_ref")
    open(joinpath(DATADIR, "settings.csv"), "w") do io
        for row in eachrow(settings_rows)
            println(io, join(row, ","))
            row[1] == "tf" && println(io, "tf_ref,", tf_ref)
        end
    end
end
