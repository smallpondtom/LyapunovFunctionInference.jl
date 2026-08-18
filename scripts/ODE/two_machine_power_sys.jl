# Two-machine power system model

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
PLOTDIR = joinpath(@__DIR__, "plot", "two_machine_power_sys")

## Generate data
f = TwoMachinePowerSystem(π / 8)  # Get the dynamics
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=30,              # number of initial conditions
    ti=0.0, tf=20.0,        # initial and final time
    dt=0.001,               # time step
    DS=1,                   # down-sampling
    x0_bnds=(-3.0, 3.0),    # initial condition bounds
    model_type="N",         # model type
    keep_unstable=true,
    filter_tol=3.0,
)
datasetting.ICs, datasetting.num_ic = square_ic(3.0, datasetting.num_ic)
X, Xdot = generate_data(datasetting, f)
@info "Total number of data points: $(size(X,2))"

## Plot the data for sanity check
fig0 = plot_training_trajectories(X, datasetting)
display(fig0)

fig1 = plot_training_phase_portrait(X, datasetting)
display(fig1)

## Infer Lyapunov function
P, Q, _, _ = infer_lyapunov(X, Xdot; Pi=1.0I(2), Qi=0.1I(2), extra_iter=3)

## Estimate the DoA
V, Vdot = quadratic_lyapunov_functions(P, f)
doa = estimate_doa(V, Vdot, 2, (-3, 3); ns=1e6, P=P)
print_doa_summary(doa)

## Plot level surface convergence and estimated DoA
fig2 = plot_cstar_convergence(doa.call)
display(fig2)

fig3 = plot_doa_results2(
    f, doa.cstar, doa.x_sample, V, Vdot, (-3, 3), (-3, 3);
    heatmap_lb=-3, meshsize=1e-2, ax2title="Two Machine Power System",
    with_samples=false, dims="N", with_Vdot_area=true,
    with_training_data=false, training_data=X,
    integration_params=(f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1,
    analytical_doa=1, with_ball=false
)
display(fig3)

## Save the figures
SAVEFIG && save_figures(PLOTDIR,
    "data.pdf" => fig0,
    "phase_portrait.pdf" => fig1,
    "cstar_convergence.png" => fig2,
    "estimated_doa_results.png" => fig3,
)
