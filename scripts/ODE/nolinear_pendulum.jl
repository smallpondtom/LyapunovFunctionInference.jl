"""
Nonlinear pendulum model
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


##########
## CONSTS
##########
SAVEFIG = false


#################
## Generate Data
#################
f = NonlinearPendulum()  # Get the operators
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=20,              # number of initial conditions
    ti=0.0, tf=20.0,        # initial and final time
    dt=0.001,               # time step
    DS=100,                 # down-sampling
    x0_bnds=(-4.0, 4.0),    # initial condition bounds
    model_type="N",         # model type
    keep_unstable=true,
    filter_tol=4.0,
)

# Import or generate data depending on the constants
datasetting.ICs, datasetting.num_ic = square_ic(4.0, datasetting.num_ic)
X, Xdot = generate_data(datasetting, f)  # Generate the data
@info "Total number of data points: $(size(X,2))"


#####################
## LyapInf settings
#####################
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
P, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2), Qi=0.2I(2))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)


##############################
## Optimize the level surface
##############################
V = (x) -> x' * P * x
Vdot = (x) -> 2*x' * P * f(x)
cstar, _, call, x_sample = LFI.sample_maxlevelsurface(
    V, Vdot, 1e5, 2, (-4,4); method="memory", history=true,
)

# V = (x) -> x' * P * x
# Vdot = (x,xdot) -> xdot' * P * x + x' * P * xdot
# cstar = LFI.sample_maxlevelsurface(
#     V, Vdot, 1e5, 2, (-4,4); method="memory", history=true,
#     with_data=true, X=X, Xdot=Xdot
# )

# Print the results
ρstar = sqrt(cstar) * ρmin
println("Optimal max level surface: ", cstar)
println("Non-optimized stability radius from NILyapInf: ", ρmin)
println("Optimal max stability radius from NILyapInf: ", ρstar)


########################################################
## Plot c convergence and SoAs for non-intrusive method
########################################################
fig1 = plot_cstar_convergence(call)
fig2 = plot_doa_results(
    f, cstar, x_sample, P, Vdot, (-4,4), (-4,4);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Nonlinear Pendulum",
    with_samples=false, dims="N", training_data=X, with_training_data=false, with_Vdot_area=false,
    integration_params=(f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.2, analytical_doa=1, with_ball=false
)
display(fig1)
display(fig2)


####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/nonlinear_pendulum/cstar_convergence.png", fig1)
    save("scripts/ODE/plot/nonlinear_pendulum/estimated_doa_results.png", fig2)
end
