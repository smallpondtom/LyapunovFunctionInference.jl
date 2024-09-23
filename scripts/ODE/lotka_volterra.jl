"""
Lotka-Volterra predator-prey model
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
ops = LotkaVolterra()  # Get the operators

# Define the data settings
datasetting = DataSetting(
    N=2,                  # dimension
    num_ic=30,            # number of initial conditions
    ti=0.0, tf=5.0,       # initial and final time
    dt=0.01,              # time step
    DS=1,                 # down-sampling
    x0_bnds=(-5.0, 5.0),  # initial condition bounds
    model_type="Q",       # model type
    keep_unstable=true,
    filter_tol=5,
)

datasetting.ICs, datasetting.num_ic = radial_ic(5.0, datasetting.num_ic)
X, Xdot = generate_data(datasetting, ops)  # Generate the data


####################
## LyapInf settings
####################
# Compute the Lyapunov Function using the intrusive LyapInf
lyapinf_options = LFI.LyapInfOptions(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    opt_max_iter=10,
    α=1e-5,
)

###########################
## Infer Lyapunov function
###########################
P, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2), Qi=0.1I(2))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)
ρskp, _ = LFI.skp_levelsurface(P, ops.A, A2=ops.A2, dims=(1,2))


##############################
## Optimize the level surface
##############################
V = (x) -> x' * P * x
Vdot = (x) -> 2*x' * P * ops.A * x + 2*x' * P * ops.A2u * (x ⊘ x)
cstar, call, x_sample = LFI.sample_maxlevelsurface(
    V, Vdot, 1e5, 2, (-5,5); method="memory", history=true,
)

# V = (x) -> x' * P * x
# Vdot = (x,xdot) -> xdot' * P * x + x' * P * xdot
# cstar = LFI.sample_maxlevelsurface(
#     V, Vdot, 1e5, 2, (-4,4); method="memory", history=true,
#     with_data=true, X=X, Xdot=Xdot
# )

# Print the results
ρstar = sqrt(cstar) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from NI-LyapInf: ", ρmin)
println("Optimal max stability radius from NI-LyapInf: ", ρstar)


####################################################################
## Plot level surface convergence and SoAs for non-intrusive method
####################################################################
fig1 = plot_cstar_convergence(call)
display(fig1)

fig2 = plot_doa_results(
    ops, cstar, x_sample, P, Vdot, (-5,5), (-5,5);
    heatmap_lb=-30, meshsize=1e-2, ax2title="Lotka-Volterra",
    with_samples=false, with_training_data=false, training_data=X,
    integration_params=(
        [ops.A, ops.A2u], datasetting.ti, datasetting.tf, 
        datasetting.dt, datasetting.model_type,
    ),
    sample_true_doa=true, rr=0.1, sample_width=0.1, 
    analytical_doa=1, mz=10,
    with_Vdot_area=false, with_ball=false, with_colorbar=false
)
display(fig2)


####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/lotka_volterra/cstar_convergence.png", fig1)
    save("scripts/ODE/plot/lotka_volterra/estimated_doa_results.png", fig2)
end

