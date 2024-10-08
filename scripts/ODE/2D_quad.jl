"""
2D Quadratic System Example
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
ops = Quad2D()  # Get the operators

# Define the data settings
datasetting = DataSetting(
    N=2,                   # dimension
    num_ic=10,            # number of initial conditions
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.01,               # time step
    DS=1,                  # down-sampling
    x0_bnds=(-5.0, 5.0),   # initial condition bounds
    model_type="Q",        # model type
    keep_unstable=true,
    filter_tol=5,
    approx_derivative=false,
)

# Generate data
datasetting.ICs, datasetting.num_ic = square_ic(5.0, datasetting.num_ic)
X, Xdot = generate_data(datasetting, ops; seed=15)  # Generate the data

@info "Total number of data points: $(size(X,2))"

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
    polynomial_order=4,
)


###########################
## Infer Lyapunov function
###########################
P, Q, cost, ∇cost = LFI.lyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P[1])
# ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)
ρskp, _ = LFI.skp_levelsurface(P[1], ops.A, A2=ops.A2, dims=(1,2))


##############################
## Optimize the level surface
##############################
# V = (x) -> x' * P * x
# Vdot = (x) -> 2*x' * P * ops.A * x + 2*x' * P * ops.A2u * (x ⊘ x)

# p = 3
# V = (x) -> x' * P[1] * x + x' * P[2] * vec(x ⊗ x)
# Vdot = (x) -> (vec(P[1])' * ⊛(1.0I(2),x) + vec(P[2])' * ⊛(1.0I(2),x,x)) * (ops.A * x + ops.A2u * (x ⊘ x))

# p = 4
V = (x) -> x' * P[1] * x + x' * P[2] * vec(x ⊗ x) + x' * P[3] * vec(x ⊗ x ⊗ x)
Vdot = (x) -> (vec(P[1])' * ⊛(1.0I(2),x) + vec(P[2])' * ⊛(1.0I(2),x,x) + vec(P[3])' * ⊛(1.0I(2),x,x,x)) * (ops.A * x + ops.A2u * (x ⊘ x))

cstar, _, call, x_sample = LFI.sample_maxlevelsurface(
    V, Vdot, 1e5, 2, (-5,5); method="memory", history=true,
)

# Vdot_ = (x,xdot) -> xdot' * P * x + x' * P * xdot
# cstar = LFI.sample_maxlevelsurface(
#     V, Vdot_, 1e5, 2, (-4,4); method="memory", history=true,
#     with_data=true, X=X, Xdot=Xdot
# )

# Print the results
ρstar = sqrt(cstar) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from NI-LyapInf: ", ρmin)
println("Optimal max stability radius from NI-LyapInf: ", ρstar)


########################################################
## Plot the level surface convergence and estimated DoA
########################################################
fig1 = plot_cstar_convergence(call)
display(fig1)

fig2 = plot_doa_results(
    ops, cstar, nothing, V, Vdot, (-5,5), (-5,5);
    heatmap_lb=-1e-10, meshsize=1e-2, ax2title="2D Quadratic",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=false, with_streamplot=true, 
    integration_params=(
        [ops.A, ops.A2u], datasetting.ti, datasetting.tf, 
        datasetting.dt, datasetting.model_type,
    ),
    sample_true_doa=true, rr=0.1, sample_width=0.1, 
    analytical_doa=1, mz=10,
    with_colorbar=false, with_ball=false
)
display(fig2)


####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/2D_quad/cstar_convergence.png", fig1)
    save("scripts/ODE/plot/2D_quad/estimated_doa_results.png", fig2)
end
