"""
Zubov's 2D System Example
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
ops = Zubov2D()  # Get the operators

# Define the data settings
datasetting = DataSetting(
    N=2,                  # dimension
    num_ic=50,           # number of initial conditions
    ti=0.0, tf=5.0,       # initial and final time
    dt=0.001,              # time step
    DS=1,                 # down-sampling
    x0_bnds=(-4.0, 4.0),  # initial condition bounds
    model_type="C",       # model type
    keep_unstable=true,
    filter_tol=4,
    approx_derivative=false,
)

datasetting.ICs, datasetting.num_ic = radial_ic(4.0, datasetting.num_ic)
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
P, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)
ρskp, _ = LFI.skp_levelsurface(P, ops.A, A3=ops.A3, dims=(1,3))


##############################
## Optimize the level surface
##############################
V = (x) -> x' * P * x
Vdot = (x) -> 2*x' * P * ops.A * x + 2*x' * P * ops.A3u * ⊘(x,3)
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
# fig1 = plot_cstar_convergence(call)
# display(fig1)

# fig2 = plot_doa_results(
#     ops, cstar, x_sample, P, Vdot, (-3,3), (-3,3);
#     heatmap_lb=-1e5, meshsize=1e-2, ax2title="Zubov 2D", dims="C",
#     with_samples=false, with_training_data=false, training_data=X,
#     with_Vdot_area=false, with_streamplot=true, 
#     integration_params=(
#         [ops.A, ops.A3u], datasetting.ti, datasetting.tf, 
#         datasetting.dt, datasetting.model_type,
#     ),
#     sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.2, 
#     analytical_doa=1, mz=10, with_ball=false
# )
# display(fig2)

x_data = vcat(
    collect(-4.0:0.05:0.20), collect(0.25:0.05:4.0), 
    4*ones(85), collect(4:-0.05:-0.25),
    collect(-0.20:-0.05:-4.0), -4*ones(85)
)
y_data = vcat(
    4*ones(85), 1 ./ collect(0.25:0.05:4.0),
    collect(0.20:-0.05:-4.0), -4*ones(86),
    1 ./ collect(-0.20:-0.05:-4.0), collect(-0.20:0.05:4.0)
)
poly_points = []
for i in eachindex(x_data)
    push!(poly_points, (x_data[i],y_data[i]))
end

fig2 = plot_doa_results(
    ops, cstar, nothing, P, Vdot, (-4,4), (-4,4);
    heatmap_lb=-30, meshsize=1e-2, ax2title="2D Zubov", dims="C",
    with_samples=false, with_training_data=false, training_data=X,
    analytical_doa=hcat(
        vcat(-4:0.1:-0.1, 0.1:0.1:4), 
        vcat(1 ./ collect(-4.0:0.1:-0.1), 1 ./ collect(0.1:0.1:4))
    ),
    poly_points=poly_points,
    with_Vdot_area=false, with_streamplot=true, with_colorbar=false,
    with_ball=false
)
display(fig2)


####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/2D_zubov/cstar_convergence.png", fig1)
    save("scripts/ODE/plot/2D_zubov/estimated_doa_results.png", fig2)
end

