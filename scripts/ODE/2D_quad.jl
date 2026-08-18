# 2D quadratic system example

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

## Constants
SAVEFIG = true
PLOTDIR = joinpath(@__DIR__, "plot", "2D_quad")

## Generate data
ops = Quad2D()  # Get the operators
datasetting = DataSetting(
    N=2,                   # dimension
    num_ic=10,             # number of initial conditions
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.01,               # time step
    DS=1,                  # down-sampling
    x0_bnds=(-5.0, 5.0),   # initial condition bounds
    model_type="Q",        # model type
    keep_unstable=true,
    filter_tol=5,
    approx_derivative=false,
)
datasetting.ICs, datasetting.num_ic = square_ic(5.0, datasetting.num_ic)
X, Xdot = generate_data(datasetting, ops; seed=15)
@info "Total number of data points: $(size(X,2))"

## Infer Lyapunov function
P, Q, cost, ∇cost = infer_lyapunov(X, Xdot; Pi=1.0I(2), opt_max_iter=10, extra_iter=3)

## Estimate the DoA
f = model_dynamics(ops, datasetting.model_type)
V, Vdot = quadratic_lyapunov_functions(P, f)
doa = estimate_doa(V, Vdot, 2, (-5, 5); ns=1e5, P=P)
ρskp, _ = LFI.skp_levelsurface(P, ops.A, A2=ops.A2, dims=(1, 2))
print_doa_summary(doa; ρskp=ρskp)

## Plot the level surface convergence and estimated DoA
fig1 = plot_cstar_convergence(doa.call)
display(fig1)

fig2 = plot_doa_results1(
    ops, doa.cstar, nothing, P, Vdot, (-5, 5), (-5, 5);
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

## Save the figures
SAVEFIG && save_figures(PLOTDIR,
    "cstar_convergence.png" => fig1,
    "estimated_doa_results.png" => fig2,
)
