"""
2D quadratic system

    ẋ₁ = -2x₁ + x₁x₂,   ẋ₂ = -x₂ + x₁x₂

Quadratic LyapInf (Algorithm 1) on the domain of interest B₅, trained on
trajectories from 16 initial conditions equally spaced on its boundary. The
level c* is estimated by ray sampling (Algorithm 2), exactly along each ray
from the polynomial operators of the system. The results are saved to
data/quad2d/ and the figure is drawn from them by `plot_benchmarks.jl`.

Run from the repository root:
    julia --project=scripts scripts/benchmark/quad2d.jl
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
R = 5.0          # radius of the domain of interest B_R
num_ic = 16      # initial conditions equally spaced on ∂B_R
tf, dt = 5.0, 0.01
τconv = 0.1      # convergence test ‖x(tf)‖ ≤ τconv
ε = 1e-3         # eigenvalue margin: εI ⪯ P ⪯ (1-ε)I on the scaled data
nγ = 10          # γ values in the window
nu = 100_000     # ray-sampling directions for c* (Algorithm 2), exact along each ray

## Data
f = quad2d()
X, Xdot = generate_data(f, circle_ic(R, num_ic); tf=tf, dt=dt, R=R, τconv=τconv)

## LyapInf
est, sweep = lyapinf_sweep(X, Xdot, f, 2; R=R, ε=ε, nγ=nγ, nu=nu, ops=quad2d_operators())

## Reference stability region
truth = true_doa(f, (-R, R), (-R, R))

## Save and plot
save_results("quad2d"; settings=["R" => R, "num_ic" => num_ic, "tf" => tf, "dt" => dt, "tau_conv" => τconv,
                                 "epsilon" => ε, "n_gamma" => nγ, "n_directions" => nu, "rays" => "exact"],
             orders=[2], estimates=[est], sweeps=[sweep], N=size(X, 2), truths=[truth])
include("plot_benchmarks.jl")
plot_example("quad2d")
