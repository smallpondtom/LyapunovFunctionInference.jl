"""
Van der Pol oscillator Model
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
FIXED_IC = false
SAVEDATA = false


########
## Main
########
ops = VanDerPol_cubic(4.0)  # Get the operators
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=10,              # number of initial conditions
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.001,               # time step
    DS=1,                   # down-sampling
    x0_bnds=(-1.5, 1.5),    # initial condition bounds
    model_type="C",         # model type
    keep_unstable=false,
    filter_tol=5,
)
if IMPORTDATA
    global X = readdlm("scripts/ODE/data/van_der_pol/X.csv", ',')
    global Xdot = readdlm("scripts/ODE/data/van_der_pol/Xdot.csv", ',')
else
    if FIXED_IC
        θ = range(0, stop=2π*(1-1/datasetting.num_ic), length=datasetting.num_ic)
        datasetting.ICs = [0.2 * [cos(θ[i]), sin(θ[i])] for i in 1:datasetting.num_ic]
        global X, Xdot = generate_data(datasetting, ops)  # Generate the data
    else
        global X, Xdot = generate_data(datasetting, ops)  # Generate the data
    end
end

## Save the data
if SAVEDATA
    writedlm("scripts/ODE/data/van_der_pol/X.txt", X)
    writedlm("scripts/ODE/data/van_der_pol/Xdot.txt", Xdot)
end

## Compute the Lyapunov Function using the intrusive LyapInf
lyapinf_options = LFI.Int_LyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    is_quad=false,
    is_cubic=true,
)
P1, Q, cost, ∇cost = LFI.Int_LyapInf(ops, X, lyapinf_options; Qi=1.0I(2))

## Compute the DoAs
ρ_min, ρ_max = LFI.DoA(P1)
ρ_est, _ = LFI.skp_stability_rad(P1, ops.A, nothing, ops.G; dims=(1,3))

## Sample the maximum level c
V1(x) = x' * P1 * x
Vdot1(x) = 2*x' * P1 * ops.A * x + 2*x' * P1 * ops.E * ⊘(x,x,x)
c_star1, c_all, x_sample = LFI.doa_sampling(
    V1,
    Vdot1,
    1e5, 2, (-3.0,3.0);
    method="memory", history=true
)

## Print the results
ρ_star1 = sqrt(c_star1) * ρ_min
println("c_star1 = ", c_star1)
println("ρ_est = ", ρ_est)
println("ρ_min = ", ρ_min)
println("ρ_star = ", ρ_star1)

## Plot c convergence and DoAs for intrusive method
fig21 = plot_cstar_convergence(c_all)
fig22 = plot_doa_results(
    ops, c_star1, x_sample, P1, Vdot1, (-3.5,3.5), (-3.5,3.5);
    heatmap_lb=-100, meshsize=1e-2, ax2title="Intrusive LyapInf: DoA", dims="C",
    with_samples=false, with_training_data=true, training_data=X
)
display(fig21)
display(fig22)

## Compute the Lyapunov function using Non-Intrusive LyapInf
lyapinf_options = LFI.NonInt_LyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
)
P2, Q, cost, ∇cost = LFI.NonInt_LyapInf(X, Xdot, lyapinf_options)

## Compute the DoAs
ρ_min, ρ_max = LFI.DoA(P2)
ρ_est, _ = LFI.skp_stability_rad(P2, ops.A, nothing, ops.G; dims=(1,3))

## Sample the maximum level c
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * ops.A * x + 2*x' * P2 * ops.E * ⊘(x,x,x)
c_star2, c_all, x_sample = LFI.doa_sampling(
    V2,
    Vdot2,
    1e5, 2, (-3.0,3.0);
    method="memory", history=true
)

## Print the results
ρ_star2 = sqrt(c_star2) * ρ_min
println("c_star1 = ", c_star2)
println("ρ_est = ", ρ_est)
println("ρ_min = ", ρ_min)
println("ρ_star = ", ρ_star2)

## Plot c convergence and DoAs for non-intrusive method
fig23 = plot_cstar_convergence(c_all)
fig24 = plot_doa_results(
    ops, c_star2, x_sample, P2, Vdot2, (-3.5,3.5), (-3.5,3.5);
    heatmap_lb=-100, meshsize=1e-2, ax2title="NI-LyapInf", dims="C",
    with_samples=false, with_training_data=true, training_data=X
)
display(fig23)
display(fig24)

## Plot the comparison of intrusive and non-intrusive methods
fig25 = plot_doa_comparison_results(
    ops.A, ops.E, c_star1, c_star2, P1, P2, Vdot1, Vdot2, (-3,3), (-3,3), ρ_est; 
    meshsize=1e-2, dims=3
)
display(fig25)

## Verify the DoA
ρ_mc, fig26 = verify_doa(
    ρ_star1, ρ_star2, ρ_est,
    ([ops.A, ops.E], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    (-3.0,3.0), 5000; M=1.0, dim=datasetting.N
)
display(fig26)

## Plot both LyapInf and NI-LyapInf on the same figure
fig27 = plot_both_doa_results(
    ops, c_star1, c_star2, P1, P2, Vdot1, Vdot2, (-3.5,3.5), (-3.5,3.5); 
    heatmap_lb=-100, meshsize=1e-2, dims="C", with_training_data=true, training_data=X
)
display(fig27)


## Plot both LyapInf and NI-LyapInf with unadjusted surface level
fig28 = plot_both_doa_results(
    ops, c_star1, c_star2, P1, P2, Vdot1, Vdot2, (-21,21), (-21,21); 
    heatmap_lb=-500, meshsize=1e-2, dims="C", with_unadjusted_level=true
)
display(fig28)

## Convergence animation
indices = vcat(1:100, 101:2:200, 201:5:400, 401:100:10000, 10001:1000:length(c_all))
convergence_animation(ops, c_all, indices, x_sample, P1, Vdot1, (-3,3), (-3,3); 
    heatmap_lb=-0.2, meshsize=1e-2, ax2title="LyapInf", dims="C",
    anim_fname="scripts/ODE/plot/van_der_pol/level_convergence.mp4")


## Save the figures
if SAVEFIG
    save("scripts/ODE/plot/van_der_pol/intrusive.png", fig22)
    save("scripts/ODE/plot/van_der_pol/nonintrusive.png", fig24)
    save("scripts/ODE/plot/van_der_pol/comparison.png", fig25)
    save("scripts/ODE/plot/van_der_pol/verify.pdf", fig26)
    save("scripts/ODE/plot/van_der_pol/intrusive_and_nonintrusive.png", fig27)
    save("scripts/ODE/plot/van_der_pol/RoA_unadjusted.png", fig28)
end