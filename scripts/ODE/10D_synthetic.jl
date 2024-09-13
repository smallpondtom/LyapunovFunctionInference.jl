"""
Synthetic 10D System Example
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
include("helper_functions/generate_ic.jl")


#############
## CONSTANTS
#############
SAMPLE = true
SAVEFIG = true
SAVEDATA = false  
IMPORTDATA = false 
FIXED_IC = false


#################
## Generate Data
#################
ops = Synthetic10D()  # Get the operators

# Define the data settings
datasetting = DataSetting(
    N=10,                    # dimension
    num_ic=50,              # number of initial conditions
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.01,               # time step
    DS=1,                 # down-sampling
    x0_bnds=(-1.0, 1.0),    # initial condition bounds
    model_type="Q",          # model type
    keep_unstable=true,
    filter_tol=1,
    approx_derivative=false,
)

# Import or generate data depending on the constants
if IMPORTDATA
    global X = readdlm("./scripts/ODE/data/10D_synthetic/X.csv", ',')
    global Xdot = readdlm("./scripts/ODE/data/10D_synthetic/Xdot.csv", ',')
else
    # if FIXED_IC
    #     datasetting.ICs, datasetting.num_ic = radial_ic(3.0, datasetting.num_ic)
    # end
    global X, Xdot = generate_data(datasetting, ops)  # Generate the data
end

## Save the data
if SAVEDATA
    writedlm("./scripts/ODE/data/10D_synthetic/X.csv", X, ",")
    writedlm("./scripts/ODE/data/10D_synthetic/Xdot.csv", Xdot, ",")
end

###############################
## Infer the Lyapunov function
###############################
# Compute the Lyapunov Function using the intrusive LyapInf
lyapinf_options = LFI.LyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    opt_max_iter=10,
)
P1, Q, cost, ∇cost = LFI.lyapinf(ops, X, lyapinf_options; Pi=1.0I(2), Qi=1.0I(2))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P1)  # min and max ellipsoid radius
ρskp, _ = LFI.skp_levelsurface(P1, ops.A, H=ops.H, dims=(1,2))  # SKP level surface


##############################
## Optimize the level surface
##############################
cstar1, call, x_sample = nothing, nothing, nothing
V1(x) = x' * P1 * x  # Lyapunov function
Vdot1(x) = 2*x' * P1 * ops.A * x + 2*x' * P1 * ops.F * (x ⊘ x)  # Lyapunov derivative
if SAMPLE  # Sample the maximum level c
    cstar1, call, x_sample = LFI.sample_maxlevelsurface(
        V1, Vdot1, 1e5, 2, (-5,5); method="memory", history=true
    )
else  # Optimize the maximum level c
    cstar1 = LFI.opt_maxlevelsurface(ops, P1, (1,2); verbose=true)
end

# Print the results
ρstar1 = sqrt(cstar1) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar1)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from LyapInf: ", ρmin)
println("Optimal max stability radius from LyapInf: ", ρstar1)


###############################################################
## Plot level surface convergence and SoA for intrusive method
###############################################################
if SAMPLE
    fig11 = plot_cstar_convergence(call)
    display(fig11)
end
fig12 = plot_doa_results(
    ops, cstar1, x_sample, P1, Vdot1, (-5,5), (-5,5);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="2D Quadratic",
    with_samples=false, with_training_data=false, 
    with_streamplot=true, training_data=X,
    # integration_params=(
    #     [ops.A, ops.F], datasetting.ti, datasetting.tf, 
    #     datasetting.dt, datasetting.model_type,
    # ),
    # sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.05, 
    # analytical_doa=1, mz=8
)
display(fig12)


#########################
## Non-Intrusive LyapInf
#########################
lyapinf_options = LFI.NILyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    assume_nonorthogonal=false,
)
P2, Q, cost, ∇cost = LFI.nilyapinf(X, Xdot, lyapinf_options; Qi=0.1I(10))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)
ρskp, _ = LFI.skp_levelsurface(P2, ops.A, A2=ops.A2, dims=(1,2))


##############################
## Optimize the level surface
##############################
cstar2, call, x_sample = nothing, nothing, nothing
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * ops.A * x + 2*x' * P2 * ops.A2u * ⊘(x,2)
if SAMPLE
    cstar2, call, x_sample = LFI.sample_maxlevelsurface(
        V2, Vdot2, 1e5, 10, (-1,1); method="memory", history=true,
    )
else
    cstar2 = LFI.opt_maxlevelsurface(ops, P2, (1,2); verbose=true)
end

# Print the results
ρstar2 = sqrt(cstar2) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar2)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from NI-LyapInf: ", ρmin)
println("Optimal max stability radius from NI-LyapInf: ", ρstar2)


####################################################################
## Plot level surface convergence and SoAs for non-intrusive method
####################################################################
if SAMPLE
    fig13 = plot_cstar_convergence(call)
    display(fig13)
end

## x1-x2

f = (x) -> [-x[1]+0.5*x[2], -0.5*x[1]-x[2]]
Vdot2 = (x) -> 2*x' * P2[1:2,1:2] * f(x)

fig14 = plot_doa_results(
    f, cstar2, x_sample, P2[1:2,1:2], Vdot2, (-4,4), (-4,4);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Synthetic 10D", dims="N",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=true, with_streamplot=true, 
    integration_params=(
        f, datasetting.ti, datasetting.tf, 
        datasetting.dt, "N",
    ),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1, 
    analytical_doa=1, mz=10, axis_labels=[L"x_1", L"x_2"]
)
display(fig14)

## x1-x9

f = (x) -> [-x[1]-0.1x[2]^2, -x[2]]
Vdot2 = (x) -> 2*x' * P2[[1,9],[1,9]] * f(x)

fig14 = plot_doa_results(
    f, cstar2, x_sample, P2[[1,9],[1,9]], Vdot2, (-4,4), (-4,4);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Synthetic 10D", dims="N",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=true, with_streamplot=true, 
    integration_params=(
        f, datasetting.ti, datasetting.tf, 
        datasetting.dt, "N",
    ),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1, 
    analytical_doa=1, mz=10, axis_labels=[L"x_1", L"x_9"]
)
display(fig14)

## x5-x7

f = (x) -> [-x[1]+0.1x[2]^2, -x[2]]
Vdot2 = (x) -> 2*x' * P2[[5,7],[5,7]] * f(x)

fig14 = plot_doa_results(
    f, cstar2, x_sample, P2[[5,7],[5,7]], Vdot2, (-4,4), (-4,4);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Synthetic 10D", dims="N",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=true, with_streamplot=true, 
    integration_params=(
        f, datasetting.ti, datasetting.tf, 
        datasetting.dt, "N",
    ),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1, 
    analytical_doa=1, mz=10, axis_labels=[L"x_5", L"x_7"]
)
display(fig14)

####################
## Save the figures
####################
if SAVEFIG
    # save("scripts/ODE/plot/10D_synthetic/intrusive.png", fig12)
    save("scripts/ODE/plot/10D_synthetic/nonintrusive.png", fig14)
    # save("scripts/ODE/plot/10D_synthetic/comparison.png", fig15)
    # save("scripts/ODE/plot/10D_synthetic/verify.pdf", fig16)
    # save("scripts/ODE/plot/10D_synthetic/intrusive_and_nonintrusive.png", fig17)
    # save("scripts/ODE/plot/10D_synthetic/RoA_unadjusted.png", fig18)
end


