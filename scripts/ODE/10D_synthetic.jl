"""
Synthetic 10D System Example
"""

##############
## Packages
##############
using CairoMakie
using Kronecker
using LinearAlgebra


################
## My modules
################
using LiftAndLearn
using LyapunovFunctionInference
using UniqueKronecker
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
SAVEFIG = true


#################
## Generate Data
#################
ops = Synthetic10D()  # Get the operators

# Define the data settings
datasetting = DataSetting(
    N=10,                  # dimension
    num_ic=50,             # number of initial conditions
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.01,               # time step
    DS=1,                  # down-sampling
    x0_bnds=(-1.0, 1.0),   # initial condition bounds
    model_type="Q",        # model type
    keep_unstable=true,
    filter_tol=1,
    approx_derivative=false,
)
X, Xdot = generate_data(datasetting, ops)  # Generate the data

####################
## LyapInf settings
####################
lyapinf_options = LFI.LyapInfOptions(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    opt_max_iter=10,
)


###########################
## Infer Lyapunov function
###########################
P, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Qi=0.1I(10))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)
ρskp, _ = LFI.skp_levelsurface(P, ops.A, A2=ops.A2, dims=(1,2))


##############################
## Optimize the level surface
##############################
V = (x) -> x' * P * x
Vdot = (x) -> 2*x' * P * ops.A * x + 2*x' * P * ops.A2u * ⊘(x,2)
cstar, call, x_sample = LFI.sample_maxlevelsurface(
    V, Vdot, 1e5, 10, (-1,1); method="memory", history=true,
)

# Print the results
ρstar = sqrt(cstar) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from NI-LyapInf: ", ρmin)
println("Optimal max stability radius from NI-LyapInf: ", ρstar)


####################################################
## Plot level surface convergence and estimated DoA
####################################################
fig1 = plot_cstar_convergence(call)
display(fig1)

## x1-x2
f = (x) -> [-x[1]+0.5*x[2], -0.5*x[1]-x[2]]
Vdot = (x) -> 2*x' * P[1:2,1:2] * f(x)

fig2 = plot_doa_results(
    f, cstar, x_sample, P[1:2,1:2], Vdot, (-4,4), (-4,4);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Synthetic 10D", dims="N",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=false, with_streamplot=true, 
    integration_params=(
        f, datasetting.ti, datasetting.tf, 
        datasetting.dt, "N",
    ),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1, 
    analytical_doa=1, mz=10, axis_labels=[L"x_1", L"x_2"],
    with_ball=false,
)
display(fig2)

## x1-x9
f = (x) -> [-x[1]-0.1x[2]^2, -x[2]]
Vdot = (x) -> 2*x' * P[[1,9],[1,9]] * f(x)

fig3 = plot_doa_results(
    f, cstar, x_sample, P[[1,9],[1,9]], Vdot, (-4,4), (-4,4);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Synthetic 10D", dims="N",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=false, with_streamplot=true, 
    integration_params=(
        f, datasetting.ti, datasetting.tf, 
        datasetting.dt, "N",
    ),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1, 
    analytical_doa=1, mz=10, axis_labels=[L"x_1", L"x_9"],
    with_ball=false
)
display(fig3)

## x5-x7
f = (x) -> [-x[1]+0.1x[2]^2, -x[2]]
Vdot = (x) -> 2*x' * P[[5,7],[5,7]] * f(x)

fig4 = plot_doa_results(
    f, cstar, x_sample, P[[5,7],[5,7]], Vdot, (-4,4), (-4,4);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Synthetic 10D", dims="N",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=false, with_streamplot=true, 
    integration_params=(
        f, datasetting.ti, datasetting.tf, 
        datasetting.dt, "N",
    ),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1, 
    analytical_doa=1, mz=10, axis_labels=[L"x_5", L"x_7"],
    with_ball=false
)
display(fig4)

####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/10D_synthetic/cstar_convergence.png", fig1)
    save("scripts/ODE/plot/10D_synthetic/estimated_doa_results_x1x2.png", fig2)
    save("scripts/ODE/plot/10D_synthetic/estimated_doa_results_x1x9.png", fig3)
    save("scripts/ODE/plot/10D_synthetic/estimated_doa_results_x5x7.png", fig4)
end


