"""
Quadratic (norm-bound) reference for the SH23 LyapInf study: the level set of
Sawant, Kramer and Peherstorfer (SKP, `LFI.skp_levelsurface` with
`published=false`, the certified bound) for the quadratic Lyapunov function
V₂(q) = q' P q that LyapInf infers for each ROM in `lyapinf_rom.jl`. The bound
is derived for quadratic functions only, so there is one SKP level per ROM,
drawn on the panels of every degree. The bound only uses the norms of the ROM
operators, so it certifies a far smaller set than ray sampling along the same
function (Algorithm 2), and is the comparison of the paper.

For each ROM, writes the level c_skp of {V₂ < c_skp}, the radius
of the largest ball inside it, and its volume fraction of B_R to
data/skp_reference.csv, and the wave-packet amplitudes it certifies to
data/skp_amplitudes.csv. `plot_lyapinf_rom.jl` draws the ellipses from these
files; `lyapinf_rom.jl` includes this file at its end.

Run from the repository root, after `lyapinf_rom.jl`:
    julia --project=scripts scripts/swifthohenberg/skp_reference.jl
"""

## Packages
using DelimitedFiles
using LinearAlgebra
using LyapunovFunctionInference
using MatrixEquations: lyapc
using Random
const LFI = LyapunovFunctionInference

## Helper functions (already loaded when this file is included by lyapinf_rom.jl)
isdefined(Main, :load_rom) || include("utilities.jl")
isdefined(Main, :skp_level) || include(joinpath(@__DIR__, "..", "utilities", "lyapinf_highdim.jl"))

DATADIR = joinpath(@__DIR__, "data")

## Settings (as in lyapinf_rom.jl)
Ω = (0.0, 4π); T = (0.0, 60.0); Nx = 2^6; dt = 1e-2; r_sh = -0.2; b = 1.8
settings = Dict(String(row[1]) => row[2] for row in eachrow(readdlm(joinpath(DATADIR, "settings.csv"), ',')))
R = settings["R"]
seed = 1
widths = vec(readdlm(joinpath(DATADIR, "threshold_amplitudes.csv"), ','; header=true)[1][:, 1])   # widths of the threshold-amplitude reference
summary, header = readdlm(joinpath(DATADIR, "summary.csv"), ','; header=true)
col(name) = summary[:, findfirst(==(name), vec(header))]
RS = unique(Int.(col("r")))

## Models
fom = SwiftHohenbergFOM(; Ω, T, Nx, dt, r=r_sh, b)
x = fom.model.xspan
xc = 0.5 * (Ω[1] + Ω[2])
V = Matrix{Float64}(readdlm(joinpath(DATADIR, "pod_basis.csv"), ','))
roms = Dict(r => load_rom(DATADIR, r) for r in RS)

## SKP level of the quadratic inferred function of every ROM
open(joinpath(DATADIR, "skp_reference.csv"), "w") do io_ref
    open(joinpath(DATADIR, "skp_amplitudes.csv"), "w") do io_amp
        println(io_ref, "r,cstar_lyapinf,cstar_skp,inscribed_radius,fraction")
        amplitudes = Dict{Int,Vector{Float64}}()
        for (r, degree, cstar) in zip(Int.(col("r")), Int.(col("degree")), col("cstar"))
            degree == 2 || continue
            P = Matrix{Float64}(readdlm(joinpath(DATADIR, "gram_r$(r)_degree$(degree).csv"), ','))
            skp = skp_level(P, roms[r], R)
            V2 = q -> dot(q, skp.P, q)                      # the quadratic function in the coordinates q
            fraction = volume_fraction(P, skp.cstar, uniform_sphere(r, 2000; rng=MersenneTwister(seed)))
            amplitudes[r] = [boundary_radius(A -> V2(A .* (V[:, 1:r]' * wave_packet(x, 1.0, w, xc))), skp.cstar, [1.0]; rmax=2.0)
                             for w in widths]
            println(io_ref, join([r, cstar, skp.cstar, skp.radius, fraction], ","))
            @info "r = $r, SKP" cstar_lyapinf = cstar cstar_skp = skp.cstar radius = skp.radius fraction = fraction
        end
        println(io_amp, "width," * join(["skp_r$(r)" for r in RS], ","))
        for (k, w) in enumerate(widths)
            println(io_amp, join([w; [amplitudes[r][k] for r in RS]], ","))
        end
    end
end
