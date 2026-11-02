# Zubov's 1D system example

## Packages
using CairoMakie
using Kronecker
using LinearAlgebra
using LyapunovFunctionInference
using UniqueKronecker
const LFI = LyapunovFunctionInference

## Helper functions
include("helper_functions/models.jl")
include("helper_functions/integrate_models.jl")  # load this before visualization.jl
include("helper_functions/visualization.jl")
include("helper_functions/generate_ic.jl")
include("helper_functions/routines.jl")

## Generate data
ops = Zubov1D()  # Get the operators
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
datasetting.ICs = range(datasetting.x0_bnds..., length=datasetting.num_ic)
X, Xdot = generate_data(datasetting, ops)

## Infer Lyapunov function
P, Q, _, _ = infer_lyapunov(X, Xdot; Qi=2.0I(1), opt_max_iter=10, extra_iter=3)

## Compute the level surfaces
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)
ρskp, _ = LFI.skp_levelsurface(P, [ops.A], A3=[ops.A3], dims=(1, 3))

## Results
println("Analytical Lyapunov matrix P: ", 1.0I(1))
println("Inferred Lyapunov matrix P: ", P)
