"""
Inverted pendulum with saturated linear feedback

    ẋ₁ = x₂,   ẋ₂ = sin(x₁) - 0.5x₂ + sat(-3x₁ - 2x₂),   |sat(u)| ≤ 0.8

The saturation keeps the actuator from holding the pendulum beyond
|x₁| = asin(0.8), so the stability region is the band between the stable
manifolds of the saddles at x₁ ≈ ±0.93. Quadratic LyapInf (Algorithm 1) on the
domain of interest B₃, trained on trajectories from 20 initial conditions
equally spaced on its boundary. The level c* is estimated by ray sampling
(Algorithm 2), with each ray scanned on a grid and refined by bisection since
f is not polynomial. The results are saved to data/sat_pend/ and the figure is
drawn from them by `plot_benchmarks.jl`.

Run from the repository root:
    julia --project=scripts scripts/benchmark/sat_pend.jl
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
b, k, umax = 0.5, (3.0, 2.0), 0.8   # damping, feedback gains, saturation limit
R = 3.0          # radius of the domain of interest B_R
num_ic = 20      # initial conditions equally spaced on ∂B_R
tf, dt = 10.0, 0.01
τconv = 0.1      # convergence test ‖x(tf)‖ ≤ τconv
ε = 1e-3         # eigenvalue margin: εI ⪯ P ⪯ (1-ε)I on the scaled data
nγ = 10          # γ values in the window
nu = 100_000     # ray-sampling directions for c* (Algorithm 2), black-box rays

## Data
f = saturated_pendulum(b=b, k=k, umax=umax)
X, Xdot = generate_data(f, circle_ic(R, num_ic); tf=tf, dt=dt, R=R, τconv=τconv)

## LyapInf
est, sweep = lyapinf_sweep(X, Xdot, f, 2; R=R, ε=ε, nγ=nγ, nu=nu)

## Reference stability region
truth = true_doa(f, (-R, R), (-R, R))

## Save and plot
save_results("sat_pend"; settings=["b" => b, "k1" => k[1], "k2" => k[2], "umax" => umax,
                                   "R" => R, "num_ic" => num_ic, "tf" => tf, "dt" => dt, "tau_conv" => τconv,
                                   "epsilon" => ε, "n_gamma" => nγ, "n_directions" => nu, "rays" => "black-box"],
             orders=[2], estimates=[est], sweeps=[sweep], N=size(X, 2), truths=[truth])
include("plot_benchmarks.jl")
plot_example("sat_pend")
