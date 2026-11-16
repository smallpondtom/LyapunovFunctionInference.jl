"""
Stability region of the rest state u ≡ 0 of the OpInf reduced models of the
bistable Nagumo equation built by `opinf_rom.jl`, for the reduced dimensions
r = 2, 5, 9.

For each ROM, SOS LyapInf (Algorithm 1) of degrees 2 and 4 is applied in the
reduced coordinates q on the domain of interest B_R, with
R measured in the discrete L² norm of the field u = V_r q, trained on ROM
trajectories from M initial conditions drawn uniformly on ∂B_R. LyapInf
only evaluates the right-hand side of the ROM along these trajectories; the
level c* is then estimated by ray sampling (Algorithm 2) from the polynomial
operators of the ROM, exactly along each ray.

The auxiliary function is h(x) = γ x'Wx with the weight W taken from the
least-squares linear model Â of the data, W = -(Â+Â')/|λmax(Â+Â')| (W ⪰ I),
as for the Swift-Hohenberg ROMs. With W = I the Lyapunov matrix P_L of Â has
condition number 2, 6 and 21 for r = 2, 5, 9, and its thin sublevel sets
limited the estimates of r = 9 to a fraction of about 1e-4 of the ball; with
W it is a multiple of the identity. The results with W = I are kept in
data/weight_identity/ and plots/weight_identity/.

The level uses 1e6 directions. With the weighted h, 1e5 directions missed, at
several γ of the r = 9 sweep, the thin set of directions along which the
decrease condition fails and certified the whole ball, inside which bumps at
the threshold of the ROM excite the plateau; 1e6 directions locate the
failure. (With W = I, 1e4 directions already missed such a set for the
quadratic estimate of r = 9.) The barrier solver runs with its
default tolerances, which suit the Zubov cost of order 1e-5 to 1e-3 of these
ROMs, with an inner iteration cap of 300, and the γ sweep stops once the
estimates have collapsed (see `lyapinf_sweep` in utilities/lyapinf_highdim.jl):
towards the upper end of the γ window the quartic solves for r = 9 took up to
an hour each for estimates of negligible volume.

References: the true stability region of each ROM on the (q₁, q₂) plane by
direct simulation, the region of the full-order model (FOM) on the same plane
(initial field V_r q), and the threshold amplitude A*(w) of centered Gaussian
bumps for the FOM, for the ROM, and as certified by each estimate.
The ROM tests run to t = 400 rather than the training horizon t = 40: near the
boundary of the region of r = 2 the trajectories converge slowly, and 307 nodes of
the (q₁, q₂) grid converge between t = 40 and t = 100 (none after t = 100 save one).
The references with t = 40 are kept in __old__/11-02-2026/nagumo_rom_references_tf40/.

Everything the figures need is saved in data/ (the Gram matrices of every γ
of the sweeps in data/sweep_grams/), and `plot_lyapinf_rom.jl` draws them
from those files alone.

Run from the repository root, after `opinf_rom.jl`:
    julia --project=scripts scripts/nagumo/lyapinf_rom.jl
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
include(joinpath(@__DIR__, "..", "benchmark", "integrator.jl"))
include(joinpath(@__DIR__, "..", "utilities", "lyapinf_highdim.jl"))

DATADIR = joinpath(@__DIR__, "data"); mkpath(DATADIR)
GRAMDIR = joinpath(DATADIR, "sweep_grams"); mkpath(GRAMDIR)

## Settings
Ω = (0.0, 20.0); T = (0.0, 40.0); Nx = 2^7; dt = 1e-2; ν = 1.0; a = 0.3   # as in opinf_rom.jl
RS = (2, 5, 9)                            # reduced dimensions
ORDERS = Dict(r => (2, 4) for r in RS)    # degrees of the SOS Lyapunov function per r
R = 5.0                                   # radius of the domain of interest (‖q‖ = ‖V_r q‖; bump thresholds lie at ‖u‖ ≈ 3-4)
num_ic = 100                              # initial conditions drawn uniformly on ∂B_R
tf, dt_rom = 40.0, 0.01                   # horizon and time step of the training trajectories
DS = 10                                   # downsampling of the training pairs
τconv = 0.1                               # convergence test ‖q(tf)‖ ≤ τconv
tf_ref = 400.0                            # horizon of the ROM convergence test of the references (see the header)
ε = 1e-3                                  # eigenvalue margin
nγ = 10                                   # γ values in the window
max_iter = 300                            # iteration cap of each inner barrier solve (see the header)
nu = 1_000_000                            # directions of the ray sampling estimate of c* (see the header)
nref = 20                                 # best directions refined by the local search
WEIGHT = :symmetric                       # weight W of the auxiliary function h = γx'Wx (see the header)
seed = 1
widths = (1.5, 2.0, 3.0, 4.0, 6.0)        # bump widths of the threshold-amplitude reference
plane = (1, 2)                            # cross-section plane in the reduced coordinates

## Full-order model and reduced models
fom = NagumoFOM(; Ω, T, Nx, dt, ν, a)
x = fom.model.xspan
xc = 0.5 * (Ω[1] + Ω[2])
V = Matrix{Float64}(readdlm(joinpath(DATADIR, "pod_basis.csv"), ','))
roms = Dict(r => load_rom(DATADIR, r) for r in RS)

"Training data of the ROM `op` of dimension r: converging trajectories from ∂B_R, every DS-th pair inside B_R."
function rom_data(op, r)
    f = rom_rhs(op)
    ICs = eachcol(R .* uniform_sphere(r, num_ic; rng=MersenneTwister(seed)))
    trajectories = [rk4(f, collect(x0); tf=tf, dt=dt_rom)[:, 1:DS:end] for x0 in ICs]
    kept = filter(X -> norm(X[:, end]) <= τconv, trajectories)
    X = reduce(hcat, [Xk[:, vec(sum(abs2, Xk, dims=1)) .<= R^2] for Xk in kept])
    @info "r = $r: kept $(length(kept)) of $(num_ic) trajectories, N = $(size(X, 2)) pairs"
    return X, reduce(hcat, f.(eachcol(X)))
end

## LyapInf
estimates = Dict{Int,Vector}()
for r in RS
    op = roms[r]
    X, Xdot = rom_data(op, r)
    dynamics = LFI.PolynomialDynamics([op.A, op.A2u, op.A3u])
    estimates[r] = [lyapinf_sweep(X, Xdot, dynamics, order; R, ε, nγ, nu, nref, seed, weight=WEIGHT, savedir=GRAMDIR, tag="r$(r)_",
                                  relative_tolerances=false, manopt_max_iter=max_iter) for order in ORDERS[r]]
    write_sweep(joinpath(DATADIR, "lyapinf_sweep_r$(r).csv"), estimates[r])
    for est in estimates[r]
        writedlm(joinpath(DATADIR, "gram_r$(r)_degree$(est.order).csv"), est.P, ',')
    end
end

## Reference stability regions on the (q₁, q₂) plane
rom_converges(f) = q0 -> converges(f, q0; tf=tf_ref, dt=dt_rom, τconv=τconv)
fom_converges(Vr) = q0 -> !escaped(simulate(fom, Vr * q0))

truths_rom = Dict(r => plane_truth(rom_converges(rom_rhs(roms[r])), plane, r, (-R, R); width=R / 40) for r in RS)
truths_fom = Dict(r => plane_truth(fom_converges(V[:, 1:r]), plane, r, (-R, R); width=R / 40) for r in RS)
writedlm(joinpath(DATADIR, "plane_grid.csv"), collect(truths_rom[first(RS)][1]), ',')
for r in RS
    writedlm(joinpath(DATADIR, "plane_truth_rom_r$(r).csv"), Int.(truths_rom[r][3]), ',')
    writedlm(joinpath(DATADIR, "plane_truth_fom_r$(r).csv"), Int.(truths_fom[r][3]), ',')
    @info "r = $r plane $(plane): ROM $(count(truths_rom[r][3])), FOM $(count(truths_fom[r][3])) of $(length(truths_rom[r][3])) nodes converge"
end

## Threshold amplitudes of centered Gaussian bumps
Astar_fom = [fom_threshold(fom, w) for w in widths]

"Threshold amplitude of the bumps of width w for the ROM of dimension r, by bisection."
function rom_threshold(r, w; lo=0.0, hi=2.0, iters=12)
    Vr = V[:, 1:r]
    test = rom_converges(rom_rhs(roms[r]))
    for _ in 1:iters
        mid = 0.5 * (lo + hi)
        test(Vr' * gaussian_bump(x, mid, w, xc)) ? (lo = mid) : (hi = mid)
    end
    return 0.5 * (lo + hi)
end

"Largest bump amplitude of width w whose reduced coordinates lie in the estimate {V ≤ c*}."
function certified_amplitude(est, r, w; Amax=2.0)
    g = V[:, 1:r]' * gaussian_bump(x, 1.0, w, xc)
    return boundary_radius(A -> est.V(A .* g), est.cstar, [1.0]; rmax=Amax)
end

Astar_rom = Dict(r => [rom_threshold(r, w) for w in widths] for r in RS)
A_cert = Dict(r => Dict(est.order => [certified_amplitude(est, r, w) for w in widths] for est in estimates[r]) for r in RS)
open(joinpath(DATADIR, "threshold_amplitudes.csv"), "w") do io
    println(io, "width,fom," * join(["rom_r$(r)" for r in RS], ",") * "," *
                join(["cert_r$(r)_degree$(o)" for r in RS for o in ORDERS[r]], ","))
    for (k, w) in enumerate(widths)
        println(io, join([w; Astar_fom[k]; [Astar_rom[r][k] for r in RS]; [A_cert[r][o][k] for r in RS for o in ORDERS[r]]], ","))
    end
end

## Summary
open(joinpath(DATADIR, "summary.csv"), "w") do io
    println(io, "r,degree,d,gamma,cstar,fraction,inscribed_radius,gap,time_s")
    for r in RS, est in estimates[r]
        println(io, join([r, est.order, size(est.P, 1), est.γ, est.cstar, est.fraction,
                          inscribed_radius(est, r), est.gap, est.time], ","))
    end
end
open(joinpath(DATADIR, "settings.csv"), "w") do io
    foreach(kv -> println(io, join(kv, ",")),
            ("R" => R, "plane_1" => plane[1], "plane_2" => plane[2], "num_ic" => num_ic, "tf" => tf, "tf_ref" => tf_ref, "epsilon" => ε,
             "n_directions" => nu, "n_refined" => nref, "eta" => log(1e6) / nu, "weight" => WEIGHT))
end
for r in RS, est in estimates[r]
    @info "r = $r, degree $(est.order)" γ = est.γ cstar = est.cstar fraction = est.fraction inscribed_radius = inscribed_radius(est, r)
end

## Quadratic (SKP) reference and plots, from the saved data
include("skp_reference.jl")
include("plot_lyapinf_rom.jl")
