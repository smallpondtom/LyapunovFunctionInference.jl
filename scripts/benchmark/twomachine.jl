"""
Two-machine power system

    ẋ₁ = x₂,   ẋ₂ = -0.5x₂ - sin(x₁ + δ) + sin(δ),   δ = π/8

SOS LyapInf (Algorithm 1) of degrees 2, 4, 6, 8 on the domain of interest B₄,
trained on trajectories from 30 initial conditions equally spaced on its
boundary. The level c* is estimated by ray sampling (Algorithm 2), with each
ray scanned on a grid and refined by bisection since f is not polynomial. The
results are saved to data/twomachine/ and the figure is drawn from them by
`plot_benchmarks.jl`.

Run from the repository root:
    julia --project=scripts scripts/benchmark/twomachine.jl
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
δ = π / 8                # load angle
ORDERS = (2, 4, 6, 8)    # degrees of the SOS Lyapunov function (p = 1, 2, 3, 4)
R = 4.0                  # radius of the domain of interest B_R
num_ic = 30              # initial conditions equally spaced on ∂B_R
tf, dt = 20.0, 0.01
τconv = 0.1              # convergence test ‖x(tf)‖ ≤ τconv
ε = 1e-3                 # eigenvalue margin: εI ⪯ P ⪯ ((1-ε)/p)I on the scaled data
nγ = 10                  # γ values in the window
nu = 100_000             # ray-sampling directions for c* (Algorithm 2), black-box rays

## Data
f = twomachine(δ)
X, Xdot = generate_data(f, circle_ic(R, num_ic); tf=tf, dt=dt, R=R, τconv=τconv)

## LyapInf
results = [lyapinf_sweep(X, Xdot, f, order; R=R, ε=ε, nγ=nγ, nu=nu) for order in ORDERS]

## Reference stability region
truth = true_doa(f, (-R, R), (-R, R))

## Save and plot
save_results("twomachine"; settings=["delta" => δ, "R" => R, "num_ic" => num_ic, "tf" => tf, "dt" => dt,
                                     "tau_conv" => τconv, "epsilon" => ε, "n_gamma" => nγ, "n_directions" => nu,
                                     "rays" => "black-box"],
             orders=collect(ORDERS), estimates=first.(results), sweeps=last.(results), N=size(X, 2), truths=[truth])
include("plot_benchmarks.jl")
plot_example("twomachine")
