"""
A stable 3D model
"""

##############
## Packages
##############
using DelimitedFiles: writedlm, readdlm
using GLMakie 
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
ops = Stable3D()  # Get the operators
datasetting = DataSetting(
    N=3,                    # dimension
    num_ic=5,              # number of initial conditions
    ti=0.0, tf=5.0,         # initial and final time
    dt=0.01,               # time step
    DS=1,                 # down-sampling
    x0_bnds=(-2.0, 2.0),    # initial condition bounds
    model_type="QC",         # model type
    keep_unstable=false,
    filter_tol=5,
)
if IMPORTDATA
    global X = readdlm("scripts/ODE/data/3D_cubic/X.csv", ',')
    global Xdot = readdlm("scripts/ODE/data/3D_cubic/Xdot.csv", ',')
else
    if FIXED_IC
        ϕ = range(0, stop=π, length=datasetting.num_ic)
        θ = range(0, stop=2π*(1-1/datasetting.num_ic), length=datasetting.num_ic)
        angles = vec(collect(Iterators.product(ϕ, θ)))
        datasetting.ICs = [3 * [sin(ϕ)*cos(θ), sin(ϕ)*sin(θ), cos(ϕ)] for (ϕ, θ) in angles]
        datasetting.num_ic = length(datasetting.ICs)
        global X, Xdot = generate_data(datasetting, ops)  # Generate the data
    else
        global X, Xdot = generate_data(datasetting, ops)  # Generate the data
    end
end

## Save the data
if SAVEDATA
    writedlm("scripts/ODE/data/3D_cubic/X.csv", X, ",")
    writedlm("scripts/ODE/data/3D_cubic/Xdot.csv", Xdot, ",")
end

## Compute the Lyapunov Function using the intrusive LyapInf
lyapinf_options = LFI.Int_LyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    is_quad=true,
    is_cubic=true,
)
P1, Q, cost, ∇cost = LFI.Int_LyapInf(ops, X, lyapinf_options; Pi=1.0I(3))

## Compute the DoAs
ρ_min, ρ_max = LFI.DoA(P1)
ρ_est, _ = LFI.skp_stability_rad(P1, ops.A, ops.H, ops.G; dims=(1,2,3))

## Sample the maximum level c
V1(x) = x' * P1 * x
Vdot1(x) = 2*x' * P1 * ops.A * x + 2*x' * P1 * ops.F * (x ⊘ x) + 2*x' * P1 * ops.E * ⊘(x,x,x)
c_star1, c_all, x_sample = LFI.doa_sampling(
    V1,
    Vdot1,
    1e5, 3, (-3.0,3.0);
    method="memory", history=true
)

## Print the results
ρ_star1 = sqrt(c_star1) * ρ_min
println("c_star1 = ", c_star1)
println("ρ_est = ", ρ_est)
println("ρ_min = ", ρ_min)
println("ρ_star = ", ρ_star1)

## Plot c convergence and DoAs for intrusive method
fig31 = plot_cstar_convergence(c_all)
fig32 = plot_doa_results_3D(
    ops, c_star1, x_sample, P1, Vdot1, (-3.0,3.0), (-3.0,3.0), (-3.0,3.0);
    meshsize=2.5e-2, ax2title="Intrusive LyapInf: DoA", dims="QC",
    with_streamplot=false, with_samples=false, animate=false,
    with_training_data=true, training_data=X
)
display(GLMakie.Screen(), fig31)
display(GLMakie.Screen(), fig32)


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
ρ_est, _ = LFI.skp_stability_rad(P2, ops.A, ops.H, ops.G; dims=(1,2,3))

## Sample the maximum level c
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * ops.A * x + 2*x' * P2 * ops.F * (x ⊘ x) + 2*x' * P2 * ops.E * ⊘(x,x,x)
c_star2, c_all, x_sample = LFI.doa_sampling(
    V2,
    Vdot2,
    1e5, 3, (-3.0,3.0);
    method="memory", history=true
)

## Print the results
ρ_star2 = sqrt(c_star2) * ρ_min
println("c_star2 = ", c_star2)
println("ρ_est = ", ρ_est)
println("ρ_min = ", ρ_min)
println("ρ_star = ", ρ_star2)

## Plot c convergence and DoAs for non-intrusive method
fig33 = plot_cstar_convergence(c_all)
fig34 = plot_doa_results_3D(
    ops, c_star2, x_sample, P2, Vdot2, (-3.0,3.0), (-3.0,3.0), (-3.0,3.0);
    meshsize=2.5e-2, ax2title="Non-Intrusive LyapInf: DoA", dims="QC",
    with_streamplot=false, with_samples=false, animate=false,
    with_training_data=true, training_data=X
)
display(GLMakie.Screen(), fig33)
display(GLMakie.Screen(), fig34)


## Plot the comparison
fig35 = plot_doa_comparison_results_3d(ρ_star1, ρ_star2, ρ_est, (-3.0,3.0))
display(GLMakie.Screen(), fig35)


## Verify the DoA
ρ_mc, fig35 = verify_doa_3D(
    ρ_star1, ρ_star2, ρ_est,
    ([ops.A, ops.F, ops.E], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    (-3.0,3.0), 12000; M=1.0, dim=datasetting.N, animate=false, show_samples_3d=true, 
    every_k_loop_sample_2d=2
)
display(GLMakie.Screen(), fig35)


## Plot both LyapInf and NI-LyapInf on the same figure
fig36 = plot_both_doa_results_3D(
    ops, c_star1, c_star2, P1, P2, Vdot1, Vdot2, (-3,3), (-3,3), (-3,3); 
    meshsize=1e-2, dims="QC", with_streamplot=false,
    with_training_data=true, training_data=X
)
display(GLMakie.Screen(), fig36)

## Save the figures
if SAVEFIG
    save("scripts/ODE/plot/3D_cubic/intrusive.png", fig32)
    save("scripts/ODE/plot/3D_cubic/nonintrusive.png", fig33)
    save("scripts/ODE/plot/3D_cubic/comparison.png", fig34)
    save("scripts/ODE/plot/3D_cubic/verify.png", fig35)
    save("scripts/ODE/plot/3D_cubic/intrusive_and_nonintrusive.png", fig36)
end