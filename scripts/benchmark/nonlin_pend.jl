"""
Nonlinear pendulum

    ẋ₁ = x₂,   ẋ₂ = -sin(x₁) - 0.5x₂

Quadratic LyapInf (Algorithm 1) on the domain of interest B₄, trained on
trajectories from 20 initial conditions equally spaced on its boundary. The
level c* is estimated by ray sampling (Algorithm 2), with each ray scanned on a
grid and refined by bisection since f is not polynomial. The results are saved
to data/nonlin_pend/ and the figure is drawn from them by `plot_benchmarks.jl`.

Run from the repository root:
    julia --project=scripts scripts/benchmark/nonlin_pend.jl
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
R = 4.0          # radius of the domain of interest B_R
num_ic = 20      # initial conditions equally spaced on ∂B_R
tf, dt = 20.0, 0.01      # tf = 10 is too short for the slow decay (rate 0.25) to pass the convergence test
τconv = 0.1      # convergence test ‖x(tf)‖ ≤ τconv
ε = 1e-3         # eigenvalue margin: εI ⪯ P ⪯ (1-ε)I on the scaled data
nγ = 10          # γ values in the window
nu = 100_000     # ray-sampling directions for c* (Algorithm 2), black-box rays

## Data
f = nonlinear_pendulum()
X, Xdot = generate_data(f, circle_ic(R, num_ic); tf=tf, dt=dt, R=R, τconv=τconv)

## LyapInf
est, sweep = lyapinf_sweep(X, Xdot, f, 2; R=R, ε=ε, nγ=nγ, nu=nu)

## Reference stability region
truth = true_doa(f, (-R, R), (-R, R))

## Save and plot
save_results("nonlin_pend"; settings=["R" => R, "num_ic" => num_ic, "tf" => tf, "dt" => dt, "tau_conv" => τconv,
                                      "epsilon" => ε, "n_gamma" => nγ, "n_directions" => nu, "rays" => "black-box"],
             orders=[2], estimates=[est], sweeps=[sweep], N=size(X, 2), truths=[truth])
include("plot_benchmarks.jl")
plot_example("nonlin_pend")
