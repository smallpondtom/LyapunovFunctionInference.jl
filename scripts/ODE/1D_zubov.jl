"""
Zubov's 1D System Example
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
ops = Zubov1D()  # Get the operators

# Define the data settings
datasetting = DataSetting(
    N=1,                  # dimension
    num_ic=16,            # number of initial conditions
    ti=0.0, tf=5.0,       # initial and final time
    dt=0.01,              # time step
    DS=1,                 # down-sampling
    x0_bnds=(-2.0, 2.0),  # initial condition bounds
    model_type="C",       # model type
    keep_unstable=true,
    filter_tol=2,
    approx_derivative=false,
)

# Import or generate data depending on the constants
datasetting.ICs = range(datasetting.x0_bnds..., length=datasetting.num_ic)
global X, Xdot = generate_data(datasetting, ops)  # Generate the data

###################
## LyapInf Options
###################
lyapinf_options = LFI.LyapInfOptions(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    opt_max_iter=10,
)


###########
## LyapInf
###########
P, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Qi=2.0I(1))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)
ρskp, _ = LFI.skp_levelsurface(P, [ops.A], A3=[ops.A3], dims=(1,3))


###########
## Result 
###########
println("Analytical Lyapunov matrix P: ", 1.0I(1))
println("Inferred Lyapunov matrix P: ", P)
