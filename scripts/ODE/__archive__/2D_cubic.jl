"""
2D Cubic System Example
"""

##############
## Packages
##############
using CairoMakie
using DelimitedFiles: writedlm, readdlm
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
    N=2,                    # dimension
    num_ic=50,              # number of initial conditions
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.001,               # time step
    DS=1,                 # down-sampling
    x0_bnds=(-4.0, 4.0),    # initial condition bounds
    model_type="C",          # model type
    keep_unstable=true,
    filter_tol=4,
)

# Import or generate data depending on the constants
θ = range(0, stop=2π*(1-1/datasetting.num_ic), length=datasetting.num_ic)
datasetting.ICs = [4.0 * [cos(θ[i]), sin(θ[i])] for i in 1:datasetting.num_ic]
X, Xdot = generate_data(datasetting, ops)  # Generate the data


###################
## LyapInf options
###################
# Compute the Lyapunov Function using the intrusive LyapInf
lyapinf_options = LFI.LyapInfOptions(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    opt_max_iter=10,
    is_quad=false,
    is_cubic=true,
    α=1e-3,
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
# V = (x) -> x' * P * x
# Vdot = (x) -> x' * (P * ops.A + ops.A' * P) * x + 2*x' * P * ops.A3u * ⊘(x,x,x)
# cstar, call, x_sample = LFI.sample_maxlevelsurface(
#     V, Vdot, 1e5, 2, (-4,4); method="memory", history=true,
# )

V = (x) -> x' * P * x
Vdot = (x,xdot) -> xdot' * P * x + x' * P * xdot
cstar = LFI.sample_maxlevelsurface(
    V, Vdot, 1e5, 2, (-4,4); method="memory", history=true,
    with_data=true, X=X, Xdot=Xdot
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
# fig1 = plot_cstar_convergence(call)
# display(fig1)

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
    heatmap_lb=-30, meshsize=1e-2, ax2title="2D Cubic", dims="C",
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
    save("scripts/ODE/plot/2D_cubic/cstar_convergence.png", fig1)
    save("scripts/ODE/plot/2D_cubic/estimated_doa_results.png", fig2)
end