"""
2D Quadratic System Example
"""

##############
## Packages
##############
using CairoMakie
using DelimitedFiles: writedlm, readdlm
using Kronecker
using LinearAlgebra
import Parameters: @with_kw
import Random: rand, rand!
import DifferentialEquations: solve, ODEProblem, RK4
import HSL_jll


################
## My modules
################
using LiftAndLearn
using LyapunovFunctionInference
const LnL = LiftAndLearn
const LFI = LyapunovFunctionInference


################
## My functions
################ 
include("helper_functions/models.jl")
include("helper_functions/integrate_models.jl")  # load this before visualization.jl
include("helper_functions/visualization.jl")


##########
## CONSTS
##########
SAMPLE = true
SAVEFIG = true
IMPORTDATA = false  # To reproduce the results in paper, set this to true
# SAVEDATA = IMPORTDATA ? false : true
FIXED_IC = true
SAVEDATA = false


########
## Main
########
ops = Quad2D()  # Get the operators
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=12,              # number of initial conditions
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.01,               # time step
    DS=1,                 # down-sampling
    x0_bnds=(-5.0, 5.0),    # initial condition bounds
    model_type="Q",          # model type
    keep_unstable=false,
    filter_tol=5,
)
if IMPORTDATA
    global X = readdlm("./scripts/ODE/data/2D_quad/X.csv", ',')
    global Xdot = readdlm("./scripts/ODE/data/2D_quad/Xdot.csv", ',')
else
    if FIXED_IC
        # Initial conditions
        # datasetting.ICs = [ 
        #     [1.0,1.0], 
        #     [1.0,-1.0], 
        #     [-4.0,4.0], 
        #     [5.0,-1.0],
        #     [-4.0,-3.0],
        #     [-4.5,0.0],
        #     [0.0,3.0],
        #     [-1.0,3.0],
        #     [3.0,3.0],
        #     [-2.0,-2.0]
        # ]
        θ = range(0, stop=2π*(1-1/datasetting.num_ic), length=datasetting.num_ic)
        datasetting.ICs = [4.5 * [cos(θ[i]), sin(θ[i])] for i in 1:datasetting.num_ic]
        global X, Xdot = generate_data(datasetting, ops)  # Generate the data
    else
        global X, Xdot = generate_data(datasetting, ops)  # Generate the data
    end
end

## Save the data
if SAVEDATA
    writedlm("./scripts/ODE/data/2D_quad/X.csv", X, ",")
    writedlm("./scripts/ODE/data/2D_quad/Xdot.csv", Xdot, ",")
end

## Compute the Lyapunov Function using the intrusive LyapInf
lyapinf_options = LFI.Int_LyapInf_options(
    extra_iter=3,
    optimizer="Ipopt",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    opt_max_iter=10,
)
P1, Q, cost, ∇cost = LFI.Int_LyapInf(ops, X, lyapinf_options; Pi=1.0I(2))

## Compute the DoAs
ρ_min, ρ_max = LFI.DoA(P1)
ρ_est, _ = LFI.skp_stability_rad(P1, ops.A, ops.H; dims=(1,2))

## Sample the maximum level c
c_star1, c_all, x_sample = nothing, nothing, nothing
if SAMPLE
    V1(x) = x' * P1 * x
    Vdot1(x) = 2*x' * P1 * ops.A * x + 2*x' * P1 * ops.F * (x ⊘ x)
    c_star1, c_all, x_sample = LFI.doa_sampling(
        V1,
        Vdot1,
        1e5, 2, (-5,5);
        method="memory", history=true, n_strata=128, uniform_state_space=true
    )
else
    V1(x) = x' * P1 * x
    Vdot1(x) = 2*x' * P1 * ops.A * x + 2*x' * P1 * ops.F * (x ⊘ x)
    ∇V1(x) = 2 * x' * P1
    ∇Vdot1(x) = 2 * (x' * ops.A + (x ⊗ x)' * ops.H) * P1 + 2 * x' * P1 * (ops.A + ops.H * (I ⊗ x + x ⊗ I))
    c_star1, _ = LFI.LEDOA(
        V1, Vdot1, ∇V1, ∇Vdot1, 2; linear_solver="ma86", verbose=true, 
        HSL_lib_path=HSL_jll.libhsl_path, ci=1e2, xi=[10,10], δ=1
    )
end

## Print the results
ρ_star1 = sqrt(c_star1) * ρ_min
println("c_star1 = ", c_star1)
println("ρ_est = ", ρ_est)
println("ρ_min = ", ρ_min)
println("ρ_star = ", ρ_star1)

## Plot c convergence and DoAs for intrusive method
fig11 = plot_cstar_convergence(c_all)
fig12 = plot_doa_results(
    ops, c_star1, x_sample, P1, Vdot1, (-5,5), (-5,5);
    heatmap_lb=-30, meshsize=1e-2, ax2title="LyapInf",
    with_samples=false, with_training_data=true, training_data=X
)
display(fig11)
display(fig12)

## Compute the Lyapunov function using Non-Intrusive LyapInf
lyapinf_options = LFI.NonInt_LyapInf_options(
    extra_iter=3,
    optimizer="ipopt",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
)
P2, Q, cost, ∇cost = LFI.NonInt_LyapInf(X, Xdot, lyapinf_options; Pi=1.0I(2))


## Compute the DoAs
ρ_min, ρ_max = LFI.DoA(P2)
ρ_est, _ = LFI.skp_stability_rad(P2, ops.A, ops.H; dims=(1,2))

## Sample the maximum level c
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * ops.A * x + 2*x' * P2 * ops.F * (x ⊘ x)
c_star2, c_all, x_sample = LFI.doa_sampling(
    V2,
    Vdot2,
    1e5, 2, (-5,5);
    method="memory", history=true, n_strata=8, uniform_state_space=true
)

## Print the results
ρ_star2 = sqrt(c_star2) * ρ_min
println("c_star1 = ", c_star2)
println("ρ_est = ", ρ_est)
println("ρ_min = ", ρ_min)
println("ρ_star = ", ρ_star2)

## Plot c convergence and DoAs for non-intrusive method
fig13 = plot_cstar_convergence(c_all)
fig14 = plot_doa_results(
    ops, c_star2, x_sample, P2, Vdot2, (-5,5), (-5,5);
    heatmap_lb=-30, meshsize=1e-2, ax2title="NI-LyapInf",
    with_samples=false
)
display(fig13)
display(fig14)

## Plot the comparison of intrusive and non-intrusive methods
fig15 = plot_doa_comparison_results(
    ops.A, ops.F, c_star1, c_star2, P1, P2, Vdot1, Vdot2, (-5,5), (-5,5), ρ_est; 
    heatmap_lb=-5, meshsize=1e-2
)
display(fig15)

## Verify the DoA using Monte Carlo
ρ_mc, fig16 = verify_doa(
    ρ_star1, ρ_star2, ρ_est, 
    ([ops.A, ops.F], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type), 
    (-5,5), 5000; M=1.0, dim=datasetting.N
)
display(fig16)

## Plot both LyapInf and NI-LyapInf on the same figure
fig17 = plot_both_doa_results(
    ops, c_star1, c_star2, P1, P2, Vdot1, Vdot2, (-5,5), (-5,5); 
    heatmap_lb=-5, meshsize=1e-2,
)
display(fig17)


## Plot both LyapInf and NI-LyapInf with unadjusted surface level
fig18 = plot_both_doa_results(
    ops, c_star1, c_star2, P1, P2, Vdot1, Vdot2, (-10,10), (-10,10); 
    heatmap_lb=-50, meshsize=1e-2, with_unadjusted_level=true
)
display(fig18)

## Convergence animation
indices = vcat(1:100, 101:2:200, 201:5:400, 401:100:10000, 10001:1000:length(c_all))
convergence_animation(ops, c_all, indices, x_sample, P1, Vdot1, (-5,5), (-5,5); 
    heatmap_lb=-5, meshsize=1e-2, ax2title="LyapInf", 
    anim_fname="scripts/ODE/plot/2D_quad/level_convergence.mp4")

## Save the figures
if SAVEFIG
    save("scripts/ODE/plot/2D_quad/intrusive.png", fig12)
    save("scripts/ODE/plot/2D_quad/nonintrusive.png", fig14)
    save("scripts/ODE/plot/2D_quad/comparison.png", fig15)
    save("scripts/ODE/plot/2D_quad/verify.pdf", fig16)
    save("scripts/ODE/plot/2D_quad/intrusive_and_nonintrusive.png", fig17)
    save("scripts/ODE/plot/2D_quad/RoA_unadjusted.png", fig18)
end
