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
SAVEFIG = false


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
    polynomial_order=2,
)

###########################
## Infer Lyapunov function
###########################
# quad
P2, Q, cost, ∇cost = LFI.lyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2))

# ## cubic
# lyapinf_options.polynomial_order = 3
# P3, Q, cost, ∇cost = LFI.lyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2))

# ## quartic
# lyapinf_options.polynomial_order = 4
# P4, Q, cost, ∇cost = LFI.lyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2), Qi=5.0I(2))

##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)
ρskp, _ = LFI.skp_levelsurface(P2, ops.A, A2=ops.A2, dims=(1,2))


##############################
## Optimize the level surface
##############################
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * ops.A * x + 2*x' * P2 * ops.A2u * (x ⊘ x)

cstar2, call, x_sample = LFI.sample_maxlevelsurface(
    V2, Vdot2, 1e5, 2, (-5,5); method="memory", history=true,
)

# ## p = 3
# V3 = (x) -> x' * P3[1] * x + x' * P3[2] * vec(x ⊗ x)
# Vdot3 = (x) -> (vec(P3[1])' * ⊛(1.0I(2),x) + vec(P3[2])' * ⊛(1.0I(2),x,x)) * (ops.A * x + ops.A2u * (x ⊘ x))

# cstar3, call, x_sample = LFI.sample_maxlevelsurface(
#     V3, Vdot3, 1e5, 2, (-5,5); method="memory", history=true,
# )

# ## p = 4
# V4 = (x) -> x' * P4[1] * x + x' * P4[2] * vec(x ⊗ x) + x' * P4[3] * vec(x ⊗ x ⊗ x)
# Vdot4 = (x) -> (vec(P4[1])' * ⊛(1.0I(2),x) + vec(P4[2])' * ⊛(1.0I(2),x,x) + vec(P4[3])' * ⊛(1.0I(2),x,x,x)) * (ops.A * x + ops.A2u * (x ⊘ x))

# cstar4, call, x_sample = LFI.sample_maxlevelsurface(
#     V4, Vdot4, 1e6, 2, (-5,5); method="memory", history=true,
# )

# Vdot_ = (x,xdot) -> xdot' * P * x + x' * P * xdot
# cstar = LFI.sample_maxlevelsurface(
#     V, Vdot_, 1e5, 2, (-4,4); method="memory", history=true,
#     with_data=true, X=X, Xdot=Xdot
# )

# Print the results
ρstar = sqrt(cstar2) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar2)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from NI-LyapInf: ", ρmin)
println("Optimal max stability radius from NI-LyapInf: ", ρstar)

# V = [V2, V3, V4]
# Vdot = [Vdot2, Vdot3, Vdot4]
# cstar = [cstar2, cstar3, cstar4]

########################################################
## Plot the level surface convergence and estimated DoA
########################################################
fig1 = plot_cstar_convergence(call)
display(fig1)

fig2 = plot_doa_results1(
    ops, cstar2, nothing, P2, Vdot2, (-5,5), (-5,5);
    heatmap_lb=-1e-10, meshsize=1e-2, ax2title="2D Quadratic",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=true, with_streamplot=true, 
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
