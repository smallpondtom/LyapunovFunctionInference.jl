# Nonlinear (trigonometric-exponential) model by Chesi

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
PLOTDIR = joinpath(@__DIR__, "plot", "trig_exp")

## Generate data
f = TrigExp()  # Get the dynamics
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=50,              # number of initial conditions
    ti=0.0, tf=10.0,        # initial and final time
    dt=0.01,                # time step
    DS=1,                   # down-sampling
    x0_bnds=(-3.0, 3.0),    # initial condition bounds
    model_type="N",         # model type
    keep_unstable=true,
    filter_tol=2.2,
)
datasetting.ICs, datasetting.num_ic = radial_ic(3.0, datasetting.num_ic)
X, Xdot = generate_data(datasetting, f)

## Plot the data for sanity check
fig0 = plot_training_trajectories(X, datasetting)
display(fig0)

## Infer Lyapunov function
P, Q, cost, ∇cost = infer_lyapunov(X, Xdot; Pi=1.0I(2), Qi=1.0I(2), extra_iter=3)

## Estimate the DoA
V, Vdot = quadratic_lyapunov_functions(P, f)
doa = estimate_doa(V, Vdot, 2, (-5, 5); ns=1e5, P=P)
print_doa_summary(doa)

## Plot level surface convergence and estimated DoA
fig1 = plot_cstar_convergence(doa.call)
display(fig1)

fig2 = plot_doa_results1(
    f, doa.cstar, doa.x_sample, P, Vdot, (-3, 3), (-3, 3);
    heatmap_lb=-1e-2, meshsize=1e-2, ax2title="Trig-Exp",
    with_samples=false, dims="N",
    with_training_data=false, training_data=X, with_Vdot_area=false,
    integration_params=(
        f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type
    ),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1,
    analytical_doa=1, with_ball=false
)
display(fig2)

## Save the figures
SAVEFIG && save_figures(PLOTDIR,
    "data.png" => fig0,
    "cstar_convergence.png" => fig1,
    "estimated_doa_results.png" => fig2,
)
