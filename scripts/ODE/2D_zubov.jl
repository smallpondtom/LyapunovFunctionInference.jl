"""
Zubov's 2D System Example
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
FIXED_IC = true


#################
## Generate Data
#################
ops = Zubov2D()  # Get the operators

# Define the data settings
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=16,              # number of initial conditions
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.01,               # time step
    DS=1,                 # down-sampling
    x0_bnds=(-3.0, 3.0),    # initial condition bounds
    model_type="C",          # model type
    keep_unstable=true,
    filter_tol=3,
    approx_derivative=false,
)

# Import or generate data depending on the constants
if IMPORTDATA
    global X = readdlm("./scripts/ODE/data/2D_zubov/X.csv", ',')
    global Xdot = readdlm("./scripts/ODE/data/2D_zubov/Xdot.csv", ',')
else
    if FIXED_IC
        datasetting.ICs, datasetting.num_ic = radial_ic(3.0, datasetting.num_ic)
    end
    global X, Xdot = generate_data(datasetting, ops)  # Generate the data
end

## Save the data
if SAVEDATA
    writedlm("./scripts/ODE/data/2D_zubov/X.csv", X, ",")
    writedlm("./scripts/ODE/data/2D_zubov/Xdot.csv", Xdot, ",")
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
P2, Q, cost, ∇cost = LFI.nilyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)
ρskp, _ = LFI.skp_levelsurface(P2, ops.A, A3=ops.A3, dims=(1,3))


##############################
## Optimize the level surface
##############################
cstar2, call, x_sample = nothing, nothing, nothing
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * ops.A * x + 2*x' * P2 * ops.A3u * ⊘(x,3)
if SAMPLE
    cstar2, call, x_sample = LFI.sample_maxlevelsurface(
        V2, Vdot2, 1e5, 2, (-5,5); method="memory", history=true,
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
fig14 = plot_doa_results(
    ops, cstar2, x_sample, P2, Vdot2, (-3,3), (-3,3);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Zubov 2D", dims="C",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=false, with_streamplot=true, 
    integration_params=(
        [ops.A, ops.A3u], datasetting.ti, datasetting.tf, 
        datasetting.dt, datasetting.model_type,
    ),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.02, 
    analytical_doa=1, mz=10
)
display(fig14)


###############################################
## Plot the comparison of LyapInf & NI-LyapInf
###############################################
fig15 = plot_doa_comparison_results(
    ops.A, ops.F, cstar1, cstar2, P1, P2, Vdot1, Vdot2, (-5,5), (-5,5), ρskp; 
    heatmap_lb=-5, meshsize=1e-2
)
display(fig15)


####################################
## Verify the SoA using Monte Carlo
####################################
ρ_mc, fig16 = verify_doa(
    ρstar1, ρstar2, ρskp, 
    ([ops.A, ops.F], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type), 
    (-5,5), 5000; M=1.0, dim=datasetting.N
)
display(fig16)


######################################################
## Plot both LyapInf and NILyapInf on the same figure
######################################################
fig17 = plot_both_doa_results(
    ops, cstar1, cstar2, P1, P2, Vdot1, Vdot2, (-5,5), (-5,5); 
    heatmap_lb=-30, meshsize=1e-2, with_training_data=true, training_data=X
)
display(fig17)


#################################################################
## Plot both LyapInf and NILyapInf with unadjusted surface level
#################################################################
fig18 = plot_both_doa_results(
    ops, cstar1, cstar2, P1, P2, Vdot1, Vdot2, (-10,10), (-10,10); 
    heatmap_lb=-50, meshsize=1e-2, with_unadjusted_level=true
)
display(fig18)


#########################
## Convergence animation
#########################
if SAMPLE 
    indices = vcat(1:100, 101:2:200, 201:5:400, 401:100:10000, 10001:1000:length(c_all))
    convergence_animation(ops, c_all, indices, x_sample, P1, Vdot1, (-5,5), (-5,5); 
        heatmap_lb=-5, meshsize=1e-2, ax2title="LyapInf", 
        anim_fname="scripts/ODE/plot/2D_zubov/level_convergence.mp4")
end


####################
## Save the figures
####################
if SAVEFIG
    # save("scripts/ODE/plot/2D_zubov/intrusive.png", fig12)
    save("scripts/ODE/plot/2D_zubov/nonintrusive.png", fig14)
    # save("scripts/ODE/plot/2D_zubov/comparison.png", fig15)
    # save("scripts/ODE/plot/2D_zubov/verify.pdf", fig16)
    # save("scripts/ODE/plot/2D_zubov/intrusive_and_nonintrusive.png", fig17)
    # save("scripts/ODE/plot/2D_zubov/RoA_unadjusted.png", fig18)
end

