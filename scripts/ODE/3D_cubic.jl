"""
A stable 3D model
"""

##############
## Packages
##############
using GLMakie 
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


############
## CONSTANTS
############
SAVEFIG = true


#################
## Generate Data
#################
ops = Stable3D()  # Get the operators

# Define the data settings
datasetting = DataSetting(
    N=3,                  # dimension
    num_ic=5,             # number of initial conditions
    ti=0.0, tf=5.0,       # initial and final time
    dt=0.01,              # time step
    DS=1,                 # down-sampling
    x0_bnds=(-3.0, 3.0),  # initial condition bounds
    model_type="QC",      # model type
    keep_unstable=true,
    filter_tol=3,
)

datasetting.ICs, datasetting.num_ic = radial_ic(3.0, datasetting.num_ic, dim=3)
X, Xdot = generate_data(datasetting, ops)  # Generate the data
@info "Total number of data points: $(size(X,2))"


####################
## LyapInf settings
####################
lyapinf_options = LFI.LyapInfOptions(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    is_quad=true,
    is_cubic=true,
)


###########################
## Infer Lyapunov function
###########################
P, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Qi=1.0I(3))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)
ρskp, _ = LFI.skp_levelsurface(P, ops.A, A2=ops.A2, A3=ops.A3, dims=(1,2,3))


##############################
## Optimize the level surface
##############################
V = (x) -> x' * P * x
Vdot = (x) -> 2*x' * P * ops.A * x + 2*x' * P * ops.A2u * (x ⊘ x) + 2*x' * P * ops.A3u * ⊘(x,x,x)
cstar, _, call, x_sample = LFI.sample_maxlevelsurface(
    V, Vdot, 1e5, 3, (-3.0,3.0); method="memory", history=true
)

# # Use data to make completely black-box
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


#########################
## 3D + 2D crosssections
#########################
fig = plot_combine_3d(
    cstar, ρstar, P, Vdot, (-3.0,3.0), (-3.0,3.0), (-3.0,3.0),
    ([ops.A, ops.A2u, ops.A3u], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    15000; meshsize=2.0e-2, ax2title=L"3D Cubic$$", dims="QC", dim=3, δ=0.1,
    views=[0.0, 0.8pi, 0.05pi], # training_data=X, 
)


####################
## 2D crosssections
####################
fig = plot_3d_crosssections(
    cstar, ρstar, P, Vdot, (-3.0,3.0), (-3.0,3.0), (-3.0,3.0),
    ([ops.A, ops.A2u, ops.A3u], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    15000; meshsize=2.0e-2, ax2title=L"3D Cubic$$", dims="QC", dim=3, δ=0.1,
    f = [
        (x) -> [-x[1], -x[2] - x[1]*x[2]],
        (x) -> [-x[1], -x[2]],
        (x) -> [-x[1], -x[2]],
    ]
)

###################################
## 2D crosssections + 3 x 3D views
###################################
fig = plot_3d_crosssections2(
    cstar, ρstar, P, Vdot, (-3.0,3.0), (-3.0,3.0), (-3.0,3.0),
    ([ops.A, ops.A2u, ops.A3u], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    1000; meshsize=2.0e-2, ax2title=L"3D Cubic$$", dims="QC", dim=3, δ=0.1,
    f = [
        (x) -> [-x[1], -x[2] - x[1]*x[2]],
        (x) -> [-x[1], -x[2]],
        (x) -> [-x[1], -x[2]],
    ],
    views =[
        [0.0, 0.89pi, 0.05pi],
        [0.0, pi, 0],
        [0.0, 1.4pi, 0.1pi],
    ],
    cmap = :Wistia
)

####################
## Save the figures
####################
if SAVEFIG
    # save("scripts/ODE/plot/3D_cubic/3d_summary_2.png", fig)
    save("scripts/ODE/plot/3D_cubic/crosssections.png", fig)
    # save("scripts/ODE/plot/3D_cubic/crosssections_and_3d.png", fig)
end