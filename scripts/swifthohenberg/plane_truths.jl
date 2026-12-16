"""
Reference stability regions of the SH23 OpInf ROMs on every coordinate plane
(qᵢ, qⱼ) of the reduced space, by direct simulation: the region of the ROM of
dimension r and the region of the full-order model (FOM) started from the field
V_r q, on the same grid and with the same convergence tests as `lyapinf_rom.jl`,
which computes the (q₁, q₂) plane only. The results feed the cross-section
figures of `plot_lyapinf_rom.jl` on the other planes.

Each plane is saved to data/planes/plane_truth_{rom,fom}_r<r>_q<i>q<j>.csv as a
0/1 matrix over the grid in data/planes/grid.csv; planes already saved are
skipped, so the script can be resumed. The grid nodes are tested in parallel
over the Julia threads.

Run from the repository root, after `opinf_rom.jl`:
    julia -t auto --project=scripts scripts/swifthohenberg/plane_truths.jl
"""

## Packages
using DelimitedFiles
using LinearAlgebra

## Helper functions
include("utilities.jl")
include(joinpath(@__DIR__, "..", "benchmark", "integrator.jl"))
include(joinpath(@__DIR__, "..", "utilities", "lyapinf_highdim.jl"))

DATADIR = joinpath(@__DIR__, "data")
PLANEDIR = joinpath(DATADIR, "planes"); mkpath(PLANEDIR)

## Settings (as in lyapinf_rom.jl)
Ω = (0.0, 4π); T = (0.0, 60.0); Nx = 2^6; dt = 1e-2; r_sh = -0.2; b = 1.8
RS = (3, 5, 7)
settings = Dict(String(row[1]) => row[2] for row in eachrow(readdlm(joinpath(DATADIR, "settings.csv"), ',')))
R = settings["R"]
dt_rom = 0.01
τconv = 0.1
tf_ref = 400.0           # horizon of the ROM convergence test, as in lyapinf_rom.jl
width = R / 40

## Models
fom = SwiftHohenbergFOM(; Ω, T, Nx, dt, r=r_sh, b)
V = Matrix{Float64}(readdlm(joinpath(DATADIR, "pod_basis.csv"), ','))
roms = Dict(r => load_rom(DATADIR, r) for r in RS)
rom_converges(f) = q0 -> converges(f, q0; tf=tf_ref, dt=dt_rom, τconv=τconv)
fom_converges(Vr) = q0 -> !escaped(simulate(fom, Vr * q0))

"Convergence mask of `test` on the plane `(i, j)` of R^r, nodes tested over the threads."
function plane_truth_threaded(test, (i, j), r, lims; width)
    embed = plane_embedding((i, j), r)
    xs = range(lims..., step=width)
    mask = falses(length(xs), length(xs))
    nodes = collect(Iterators.product(eachindex(xs), eachindex(xs)))
    Threads.@threads for (k, l) in nodes
        mask[k, l] = test(embed(xs[k], xs[l]))
    end
    return xs, xs, mask
end

## All coordinate planes of every ROM
@info "Threads: $(Threads.nthreads())"
grid = range(-R, R, step=width)
writedlm(joinpath(PLANEDIR, "grid.csv"), collect(grid), ',')
for r in RS, i in 1:r, j in i+1:r
    for (name, test) in (("rom", rom_converges(rom_rhs(roms[r]))), ("fom", fom_converges(V[:, 1:r])))
        path = joinpath(PLANEDIR, "plane_truth_$(name)_r$(r)_q$(i)q$(j).csv")
        isfile(path) && continue
        t0 = time()
        _, _, mask = plane_truth_threaded(test, (i, j), r, (-R, R); width)
        writedlm(path, Int.(mask), ',')
        @info "r = $r plane ($i, $j) $(name): $(count(mask)) of $(length(mask)) nodes converge ($(round(time() - t0, digits=1)) s)"
    end
end
