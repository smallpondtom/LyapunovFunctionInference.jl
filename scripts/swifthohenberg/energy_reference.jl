"""
Energy reference for the SH23 study: the function V = ‖q‖²/(2R²), i.e.
P = I/2 in the scaled coordinates, certified on the domain of interest B_R by
ray sampling (Algorithm 2) for every ROM of `lyapinf_rom.jl`, with its covered
fraction, largest certified ball, and the wave-packet amplitudes it certifies,
for comparison with the inferred functions. The linear operator of SH23 is
self-adjoint, so the energy is a Lyapunov function of the linearization of
every Galerkin ROM, and the OpInf operators are close to symmetric; no data
enter this reference.

The level is estimated with ten times the directions of the experiment
(n_u = 1e6): the directions along which the energy of the r = 7 ROM stops
decreasing occupy a solid angle so small that one seed of 1e5 directions
misses them and certifies the whole ball, inside which the wave packets at
the threshold grow into the pattern (see `direction_check.jl` and
data/direction_check.log).

Writes data/reference_energy.csv and data/energy_amplitudes.csv.

Run from the repository root, after `lyapinf_rom.jl`:
    julia --project=scripts scripts/swifthohenberg/energy_reference.jl
"""

## Packages
using DelimitedFiles
using LinearAlgebra
using LyapunovFunctionInference
using MatrixEquations: lyapc
using Random
const LFI = LyapunovFunctionInference

## Helper functions
include("utilities.jl")
include(joinpath(@__DIR__, "..", "utilities", "lyapinf_highdim.jl"))

DATADIR = joinpath(@__DIR__, "data")

## Settings (as in lyapinf_rom.jl, except for the number of directions)
Ω = (0.0, 4π); T = (0.0, 60.0); Nx = 2^6; dt = 1e-2; r_sh = -0.2; b = 1.8
RS = (3, 5, 7)
settings = Dict(String(row[1]) => row[2] for row in eachrow(readdlm(joinpath(DATADIR, "settings.csv"), ',')))
R = settings["R"]
nu = 1_000_000                            # directions of the ray sampling estimate (see the header)
nref = Int(settings["n_refined"])
seed = 1
widths = (1.5, 2.0, 2.5, 3.0, 4.0)        # envelope widths of the threshold-amplitude reference

## Models
fom = SwiftHohenbergFOM(; Ω, T, Nx, dt, r=r_sh, b)
x = fom.model.xspan
xc = 0.5 * (Ω[1] + Ω[2])
V = Matrix{Float64}(readdlm(joinpath(DATADIR, "pod_basis.csv"), ','))

## Energy of each ROM, certified on B_R
open(joinpath(DATADIR, "reference_energy.csv"), "w") do io_ref
    open(joinpath(DATADIR, "energy_amplitudes.csv"), "w") do io_amp
        println(io_ref, "r,cstar,c_hat,first_failure,fraction,inscribed_radius,n_directions")
        println(io_amp, "width," * join(["energy_r$(r)" for r in RS], ","))
        amplitudes = Dict{Int,Vector{Float64}}()
        for r in RS
            op = load_rom(DATADIR, r)
            P = Matrix(0.5I, r, r)
            fR = scaled_dynamics(LFI.PolynomialDynamics([op.A, op.A2u, op.A3u]), R)
            level = estimate_cstar(P, fR, r; nu, nref, seed)
            Vs, _ = LFI.sos_lyapunov_functions(P, r; f=q -> fR(q))
            fraction = volume_fraction(P, level.cstar, uniform_sphere(r, 2000; rng=MersenneTwister(seed)))
            ball = R * sqrt(level.cstar / eigmax(Symmetric(P)))
            Vfull = q -> Vs(q ./ R)
            amplitudes[r] = [boundary_radius(A -> Vfull(A .* (V[:, 1:r]' * wave_packet(x, 1.0, w, xc))), level.cstar, [1.0]; rmax=2.0)
                             for w in widths]
            println(io_ref, join([r, level.cstar, level.chat, R * norm(level.xhat), fraction, ball, nu], ","))
            @info "r = $r energy" cstar = level.cstar first_failure = R * norm(level.xhat) fraction = fraction ball = ball
        end
        for (k, w) in enumerate(widths)
            println(io_amp, join([w; [amplitudes[r][k] for r in RS]], ","))
        end
    end
end
