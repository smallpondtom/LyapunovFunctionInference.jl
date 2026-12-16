"""
Stability region of the trivial state u ≡ 0 of the OpInf reduced models of the
subcritical Swift-Hohenberg equation (SH23) built by `opinf_rom.jl`, for the
reduced dimensions in RS. The experiment mirrors scripts/nagumo/lyapinf_rom.jl;
see that file for the choices of the solver settings (number of ray-sampling
directions, inner iteration cap, γ sweep).

For each ROM, SOS LyapInf (Algorithm 1) of degrees 2 and 4 is applied in the
reduced coordinates q, with the certificate evaluated on the domain of
interest B_R, R measured in the discrete L² norm of the field u = V_r q.
Unlike the Nagumo study, the training data come from a smaller ball: M
initial conditions drawn uniformly on ∂B_{ρR}, for the data radii ρ in RHOS,
and the pair (ρ, γ) of each degree is selected by the covered fraction of
B_R, as γ alone is in the Nagumo study. The reason is the quadratic
nonlinearity b u² of SH23, which is comparable to the linear term already at
amplitude 0.1: pairs far from the origin dominate the Zubov residual of a
low-degree ansatz, and for the stiffer ROMs (the linearization of r = 7 has
eigenvalues between -0.2 and -63, so its Lyapunov matrix has condition number
≈ 300) the fit on data from ∂B_R leaves the Lyapunov cone of the
linearization at every γ and certifies nothing. The level c* is estimated by
ray sampling (Algorithm 2) from the polynomial operators of the ROM, exactly
along each ray, on the full domain B_R whatever the data radius, so the
certificate does not depend on where the data came from.

The auxiliary function is weighted, h(x) = γ x'Wx with W the normalized
negative symmetric part of the least-squares linear model of the data
(`auxiliary_weight` in utilities/lyapinf_highdim.jl, WEIGHT = :symmetric).
With h = γ‖x‖² (WEIGHT = :identity, the paper's benchmarks) the quadratic part
of the Zubov solution solves Â'P + PÂ = -I, whose sublevel sets are thin
along the slow critical mode of the stiff ROMs (condition number ≈ 300 for
r = 7), and the r = 7 estimates certified under a fifth of the packet
thresholds; with the weighted h the same equation has a solution close to the
identity, since the linear part of SH23 is self-adjoint. The results for
WEIGHT = :identity are kept in data/weight_identity/ and plots/weight_identity/.

The level is estimated with 1e6 directions: with the weighted h, the
directions along which the decrease condition of some r = 7 functions fails
occupy a solid angle below the resolution of 1e5 directions, and one seed of
1e5 certified wave packets above the threshold of the ROM.

A reference that needs no data, the energy V = ‖q‖²/(2R²), is certified the
same way by `energy_reference.jl` (with more directions; see that file).

References: the true stability region of each ROM on the (q₁, q₂) plane by
direct simulation, the region of the full-order model (FOM) on the same plane
(initial field V_r q), and the threshold amplitude A*(w) of centered wave
packets A cos(x - x_c) exp(-((x - x_c)/w)²) for the FOM, for the ROM, and as
certified by each estimate. Narrow packets carry damped off-critical
wavenumbers and need larger amplitudes to excite the pattern, so A*(w)
decreases with w towards the threshold of the critical mode cos x.
The ROM tests run to t = 400 as in the Nagumo study. The horizon t = 60 of the
training trajectories gives the same regions on the (q₁, q₂) grid and the same
thresholds for every r.

Everything the figures need is saved in data/ (the Gram matrices of every γ
of the sweeps in data/sweep_grams/), and `plot_lyapinf_rom.jl` draws them
from those files alone. The reduced dimensions can be run in separate
processes (`julia ... lyapinf_rom.jl 7`); each run writes its own
summary_r<r>.csv and threshold_amplitudes_r<r>.csv and merges all that exist
into summary.csv and threshold_amplitudes.csv.

Run from the repository root, after `opinf_rom.jl`:
    julia --project=scripts scripts/swifthohenberg/lyapinf_rom.jl [r ...]
    julia --project=scripts scripts/swifthohenberg/plot_lyapinf_rom.jl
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
Ω = (0.0, 4π); T = (0.0, 60.0); Nx = 2^6; dt = 1e-2; r_sh = -0.2; b = 1.8   # as in opinf_rom.jl
RS_ALL = (3, 5, 7)                        # reduced dimensions (saved by opinf_rom.jl)
RS = isempty(ARGS) ? RS_ALL : Tuple(parse.(Int, ARGS))
ORDERS = Dict(r => (2, 4) for r in RS)    # degrees of the SOS Lyapunov function per r
R = 3.5                                   # radius of the domain of interest (‖q‖ = ‖V_r q‖; packet thresholds lie at ‖u‖ ≈ 2.0-2.2, the pattern at ≈ 6.8)
RHOS = (1.0, 0.5, 0.25)                   # data radii ρ: initial conditions on ∂B_{ρR}, pairs inside B_{ρR} (see the header)
num_ic = 100                              # initial conditions drawn uniformly on ∂B_{ρR}
tf, dt_rom = 60.0, 0.01                   # horizon and time step of the training trajectories
DS = 10                                   # downsampling of the training pairs
τconv = 0.1                               # convergence test ‖q(tf)‖ ≤ τconv
tf_ref = 400.0                            # horizon of the ROM convergence test of the references (see the header)
ε = 1e-3                                  # eigenvalue margin
nγ = 10                                   # γ values in the window
max_iter = 300                            # iteration cap of each inner barrier solve
nu = 1_000_000                            # directions of the ray sampling estimate of c* (see the header)
WEIGHT = :symmetric                       # weight W of the auxiliary function h = γ x'Wx (see the header)
nref = 20                                 # best directions refined by the local search
seed = 1
widths = (1.5, 2.0, 2.5, 3.0, 4.0)        # envelope widths of the threshold-amplitude reference
plane = (1, 2)                            # cross-section plane in the reduced coordinates

## Full-order model and reduced models
fom = SwiftHohenbergFOM(; Ω, T, Nx, dt, r=r_sh, b)
x = fom.model.xspan
xc = 0.5 * (Ω[1] + Ω[2])
V = Matrix{Float64}(readdlm(joinpath(DATADIR, "pod_basis.csv"), ','))
roms = Dict(r => load_rom(DATADIR, r) for r in RS)

"Training data of the ROM `op` of dimension r: converging trajectories from ∂B_{ρR}, every DS-th pair inside B_{ρR}."
function rom_data(op, r, ρ)
    f = rom_rhs(op)
    ICs = eachcol(ρ * R .* uniform_sphere(r, num_ic; rng=MersenneTwister(seed)))
    trajectories = [rk4(f, collect(x0); tf=tf, dt=dt_rom)[:, 1:DS:end] for x0 in ICs]
    kept = filter(X -> norm(X[:, end]) <= τconv, trajectories)
    X = reduce(hcat, [Xk[:, vec(sum(abs2, Xk, dims=1)) .<= (ρ * R)^2] for Xk in kept])
    @info "r = $r, ρ = $ρ: kept $(length(kept)) of $(num_ic) trajectories, N = $(size(X, 2)) pairs"
    return X, reduce(hcat, f.(eachcol(X))), length(kept)
end

## LyapInf: sweep over the data radius ρ and over γ, selection by the covered fraction of B_R
estimates = Dict{Int,Vector}()
for r in RS
    op = roms[r]
    dynamics = LFI.PolynomialDynamics([op.A, op.A2u, op.A3u])
    candidates = Dict(order => [] for order in ORDERS[r])
    for ρ in RHOS
        X, Xdot, nkept = rom_data(op, r, ρ)
        sweeps = [lyapinf_sweep(X, Xdot, dynamics, order; R, ε, nγ, nu, nref, seed, weight=WEIGHT, savedir=GRAMDIR, tag="r$(r)_rho$(ρ)_",
                                relative_tolerances=false, manopt_max_iter=max_iter) for order in ORDERS[r]]
        write_sweep(joinpath(DATADIR, "lyapinf_sweep_r$(r)_rho$(ρ).csv"), sweeps)
        for est in sweeps
            push!(candidates[est.order], merge(est, (rho=ρ, kept=nkept, N=size(X, 2))))
        end
    end
    estimates[r] = [argmax(est -> est.fraction, candidates[order]) for order in ORDERS[r]]
    for est in estimates[r]
        writedlm(joinpath(DATADIR, "gram_r$(r)_degree$(est.order).csv"), est.P, ',')
        @info "r = $r, degree $(est.order): selected ρ = $(est.rho), γ = $(est.γ)" cstar = est.cstar fraction = est.fraction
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

## Threshold amplitudes of centered wave packets
Astar_fom = [fom_threshold(fom, w) for w in widths]

"Threshold amplitude of the wave packets of width w for the ROM of dimension r, by bisection."
function rom_threshold(r, w; lo=0.0, hi=2.0, iters=12)
    Vr = V[:, 1:r]
    test = rom_converges(rom_rhs(roms[r]))
    for _ in 1:iters
        mid = 0.5 * (lo + hi)
        test(Vr' * wave_packet(x, mid, w, xc)) ? (lo = mid) : (hi = mid)
    end
    return 0.5 * (lo + hi)
end

"Largest packet amplitude of width w whose reduced coordinates lie in the estimate {V ≤ c*}."
function certified_amplitude(est, r, w; Amax=2.0)
    g = V[:, 1:r]' * wave_packet(x, 1.0, w, xc)
    return boundary_radius(A -> est.V(A .* g), est.cstar, [1.0]; rmax=Amax)
end

Astar_rom = Dict(r => [rom_threshold(r, w) for w in widths] for r in RS)
A_cert = Dict(r => Dict(est.order => [certified_amplitude(est, r, w) for w in widths] for est in estimates[r]) for r in RS)
for r in RS
    open(joinpath(DATADIR, "threshold_amplitudes_r$(r).csv"), "w") do io
        println(io, "width,fom,rom_r$(r)," * join(["cert_r$(r)_degree$(o)" for o in ORDERS[r]], ","))
        for (k, w) in enumerate(widths)
            println(io, join([w; Astar_fom[k]; Astar_rom[r][k]; [A_cert[r][o][k] for o in ORDERS[r]]], ","))
        end
    end
end

## Summary (per r, then merged over the dimensions that have been run)
for r in RS
    open(joinpath(DATADIR, "summary_r$(r).csv"), "w") do io
        println(io, "r,degree,d,data_radius,kept,N,gamma,cstar,fraction,inscribed_radius,gap,time_s")
        for est in estimates[r]
            println(io, join([r, est.order, size(est.P, 1), est.rho, est.kept, est.N, est.γ, est.cstar, est.fraction,
                              inscribed_radius(est, r), est.gap, est.time], ","))
        end
    end
end

"Concatenate the per-r files `prefix_r<r>.csv` of the dimensions that exist into `prefix.csv` (rows or, for the amplitudes, columns)."
function merge_files(prefix; by_columns=false)
    rs = filter(r -> isfile(joinpath(DATADIR, "$(prefix)_r$(r).csv")), RS_ALL)
    parts = [readdlm(joinpath(DATADIR, "$(prefix)_r$(r).csv"), ','; header=true) for r in rs]
    if by_columns
        header = vcat(vec(parts[1][2])[1:2], [h for (M, hdr) in parts for h in vec(hdr)[3:end]])
        body = hcat(parts[1][1][:, 1:2], [M[:, 3:end] for (M, hdr) in parts]...)
    else
        header = vec(parts[1][2])
        body = vcat([M for (M, hdr) in parts]...)
    end
    open(joinpath(DATADIR, "$(prefix).csv"), "w") do io
        println(io, join(header, ","))
        for row in eachrow(body)
            println(io, join(row, ","))
        end
    end
end
merge_files("summary")
merge_files("threshold_amplitudes"; by_columns=true)

open(joinpath(DATADIR, "settings.csv"), "w") do io
    foreach(kv -> println(io, join(kv, ",")),
            ("R" => R, "plane_1" => plane[1], "plane_2" => plane[2], "num_ic" => num_ic, "tf" => tf, "tf_ref" => tf_ref, "epsilon" => ε,
             "n_directions" => nu, "n_refined" => nref, "eta" => log(1e6) / nu, "data_radii" => join(RHOS, " "), "weight" => WEIGHT))
end
for r in RS, est in estimates[r]
    @info "r = $r, degree $(est.order)" ρ = est.rho γ = est.γ cstar = est.cstar fraction = est.fraction inscribed_radius = inscribed_radius(est, r)
end

## Quadratic (SKP) reference of every inferred function, from the saved data
include("skp_reference.jl")
