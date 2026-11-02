"""
(Reverse) Van der Pol oscillator

    ẋ₁ = -x₂,   ẋ₂ = x₁ - μ(1 - x₁²)x₂

SOS LyapInf (Algorithm 1) of degrees 2, 4, 6, 8 on the domain of interest B₃,
trained on trajectories from 10 initial conditions equally spaced on the
circle of radius 1.5. The true stability region is the interior of the limit
cycle of the forward-time oscillator. The level c* is estimated by ray
sampling (Algorithm 2), exactly along each ray from the polynomial operators
of the system. The results are saved to data/vanderpol/ and the figure is
drawn from them by `plot_benchmarks.jl`.

Run from the repository root:
    julia --project=scripts scripts/benchmark/vanderpol.jl
"""

## Packages
using CairoMakie
using DelimitedFiles
using LinearAlgebra
using LyapunovFunctionInference
using MatrixEquations: lyapc
using Random
const LFI = LyapunovFunctionInference

## Helper functions
include("models.jl")
include("integrator.jl")
include("initial_conditions.jl")
include("utilities.jl")

## Settings
μ = 1.0                  # damping
ORDERS = (2, 4, 6, 8)    # degrees of the SOS Lyapunov function (p = 1, 2, 3, 4)
R = 3.0                  # radius of the domain of interest B_R
num_ic = 10              # initial conditions equally spaced on the circle of radius ic_radius
ic_radius = 1.5
tf, dt = 10.0, 0.01      # long enough for every trajectory to pass the convergence test
τconv = 0.1              # convergence test ‖x(tf)‖ ≤ τconv
ε = 1e-3                 # eigenvalue margin: εI ⪯ P ⪯ ((1-ε)/p)I on the scaled data
nγ = 10                  # γ values in the window
nu = 100_000             # ray-sampling directions for c* (Algorithm 2), exact along each ray
plot_lim = 3.5           # plotting window [-plot_lim, plot_lim]²

## Data
f = vanderpol(μ)
X, Xdot = generate_data(f, circle_ic(ic_radius, num_ic); tf=tf, dt=dt, R=R, τconv=τconv)

## LyapInf
results = [lyapinf_sweep(X, Xdot, f, order; R=R, ε=ε, nγ=nγ, nu=nu, ops=vanderpol_operators(μ)) for order in ORDERS]

## Reference stability region: the interior of the limit cycle
truth = vanderpol_limit_cycle(μ)

## Save and plot
save_results("vanderpol"; settings=["mu" => μ, "R" => R, "num_ic" => num_ic, "ic_radius" => ic_radius,
                                    "tf" => tf, "dt" => dt, "tau_conv" => τconv, "epsilon" => ε, "n_gamma" => nγ,
                                    "n_directions" => nu, "rays" => "exact", "plot_lim" => plot_lim],
             orders=collect(ORDERS), estimates=first.(results), sweeps=last.(results), N=size(X, 2), truths=truth)
include("plot_benchmarks.jl")
plot_example("vanderpol")
