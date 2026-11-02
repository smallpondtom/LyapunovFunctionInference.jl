"""
Lotka–Volterra predator–prey model (shifted to the coexistence equilibrium)

    ẋ₁ = -1.5x₁ - 1.5x₂ - 0.5x₁² - 0.5x₁x₂,   ẋ₂ = 3x₁ + x₁x₂

Quartic LyapInf (Algorithm 1, p = 2) on the domain of interest B₆, trained on
trajectories from 60 initial conditions equally spaced on its boundary. A
quadratic V cannot do much here: the largest region any quadratic certifies is
only about a quarter of the quartic estimate. The level c* is estimated by ray
sampling (Algorithm 2), exactly along each ray from the polynomial operators
of the system. The results are saved to data/lotka_volterra/ and the figure is
drawn from them by `plot_benchmarks.jl`.

Run from the repository root:
    julia --project=scripts scripts/benchmark/lotka_volterra.jl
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
R = 6.0          # radius of the domain of interest B_R
num_ic = 60      # initial conditions equally spaced on ∂B_R
tf, dt = 10.0, 0.01
τconv = 0.1      # convergence test ‖x(tf)‖ ≤ τconv
ε = 1e-3         # eigenvalue margin: εI ⪯ P ⪯ ((1-ε)/p)I on the scaled data
nγ = 10          # γ values in the window
nu = 100_000     # ray-sampling directions for c* (Algorithm 2), exact along each ray

## Data
f = lotka_volterra()
X, Xdot = generate_data(f, circle_ic(R, num_ic); tf=tf, dt=dt, R=R, τconv=τconv)

## LyapInf
est, sweep = lyapinf_sweep(X, Xdot, f, 4; R=R, ε=ε, nγ=nγ, nu=nu, ops=lotka_volterra_operators())

## Reference stability region
truth = true_doa(f, (-R, R), (-R, R))

## Save and plot
save_results("lotka_volterra"; settings=["R" => R, "num_ic" => num_ic, "tf" => tf, "dt" => dt, "tau_conv" => τconv,
                                         "epsilon" => ε, "n_gamma" => nγ, "n_directions" => nu, "rays" => "exact"],
             orders=[4], estimates=[est], sweeps=[sweep], N=size(X, 2), truths=[truth])
include("plot_benchmarks.jl")
plot_example("lotka_volterra")
