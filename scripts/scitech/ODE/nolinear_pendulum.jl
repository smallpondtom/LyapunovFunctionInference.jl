# Nonlinear pendulum model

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
PLOTDIR = joinpath(@__DIR__, "plot", "nonlinear_pendulum")

## Generate data
f = NonlinearPendulum()  # Get the dynamics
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
datasetting.ICs, datasetting.num_ic = square_ic(4.0, datasetting.num_ic)
X, Xdot = generate_data(datasetting, f)
@info "Total number of data points: $(size(X,2))"

## Infer Lyapunov function
P, Q, _, _ = infer_lyapunov(X, Xdot; Pi=1.0I(2), Qi=0.2I(2), opt_max_iter=10, extra_iter=3)

## Estimate the DoA
V, Vdot = quadratic_lyapunov_functions(P, f)
doa = estimate_doa(V, Vdot, 2, (-4, 4); ns=1e5, P=P)
print_doa_summary(doa)

## Plot level surface convergence and estimated DoA
fig1 = plot_cstar_convergence(doa.call)
display(fig1)

fig2 = plot_doa_results1(
    f, doa.cstar, doa.x_sample, P, Vdot, (-4, 4), (-4, 4);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Nonlinear Pendulum",
    with_samples=false, dims="N", training_data=X, with_training_data=false,
    with_Vdot_area=false,
    integration_params=(f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.2,
    analytical_doa=1, with_ball=false
)
display(fig2)

## Save the figures
SAVEFIG && save_figures(PLOTDIR,
    "cstar_convergence.png" => fig1,
    "estimated_doa_results.png" => fig2,
)
