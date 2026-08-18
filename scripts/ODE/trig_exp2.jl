# Nonlinear (trigonometric-exponential) model by Chesi (original version)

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
PLOTDIR = joinpath(@__DIR__, "plot", "trig_exp2")

## Generate data
f = TrigExp2()  # Get the dynamics
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=30,              # number of initial conditions
    ti=0.0, tf=10.0,        # initial and final time
    dt=0.01,                # time step
    DS=1,                   # down-sampling
    x0_bnds=(-3.0, 3.0),    # initial condition bounds
    model_type="N",         # model type
    keep_unstable=true,
    filter_tol=3.0,
)
X, Xdot = generate_data(datasetting, f; seed=5)
@info "Total number of data points: $(size(X,2))"

## Plot the data for sanity check
fig0 = plot_training_trajectories(X, datasetting)
display(fig0)

## Infer Lyapunov function
P, Q, _, _ = infer_lyapunov(X, Xdot; Pi=1.0I(2), Qi=0.01I(2), extra_iter=3)

## Estimate the DoA
V, Vdot = quadratic_lyapunov_functions(P, f)
doa = estimate_doa(V, Vdot, 2, (-3, 3); ns=1e5, P=P)
print_doa_summary(doa)

## Plot level surface convergence and estimated DoA
fig1 = plot_cstar_convergence(doa.call)
display(fig1)

fig2 = plot_doa_results2(
    f, doa.cstar, doa.x_sample, V, Vdot, (-10, 10), (-10, 10);
    heatmap_lb=-1e-5, meshsize=1e-2, ax2title="Trig-Exp Nonlinear",
    with_samples=false, dims="N", with_training_data=false, training_data=X,
    integration_params=(f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.5,
    analytical_doa=1, with_Vdot_area=false, with_ball=false
)
display(fig2)

## Save the figures
SAVEFIG && save_figures(PLOTDIR,
    "data.png" => fig0,
    "cstar_convergence.png" => fig1,
    "estimated_doa_results.png" => fig2,
)
