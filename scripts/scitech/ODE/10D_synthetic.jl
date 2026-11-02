# Synthetic 10D system example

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
PLOTDIR = joinpath(@__DIR__, "plot", "10D_synthetic")

## Routine functions
# Plot the estimated DoA projected onto the coordinate plane (i, j) with the
# reduced planar dynamics fij
function plot_doa_projection(fij, doa, P, dims, datasetting; kwargs...)
    Pij = P[[dims...], [dims...]]
    Vdotij = (x) -> 2 * (x' * Pij * fij(x))
    return plot_doa_results1(
        fij, doa.cstar, doa.x_sample, Pij, Vdotij, (-4, 4), (-4, 4);
        heatmap_lb=-1e5, meshsize=1e-2, ax2title="Synthetic 10D", dims="N",
        with_samples=false, with_training_data=false,
        with_Vdot_area=false, with_streamplot=true,
        integration_params=(
            fij, datasetting.ti, datasetting.tf,
            datasetting.dt, "N",
        ),
        sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1,
        analytical_doa=1, mz=10, with_ball=false,
        axis_labels=[L"x_{%$(dims[1])}", L"x_{%$(dims[2])}"],
        kwargs...
    )
end

## Generate data
ops = Synthetic10D()  # Get the operators
datasetting = DataSetting(
    N=10,                  # dimension
    num_ic=50,             # number of initial conditions
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.01,               # time step
    DS=1,                  # down-sampling
    x0_bnds=(-1.0, 1.0),   # initial condition bounds
    model_type="Q",        # model type
    keep_unstable=true,
    filter_tol=1,
    approx_derivative=false,
)
X, Xdot = generate_data(datasetting, ops)

## Infer Lyapunov function
P, Q, _, _ = infer_lyapunov(X, Xdot; Qi=0.1I(10), opt_max_iter=10, extra_iter=3)

## Estimate the DoA
f = model_dynamics(ops, datasetting.model_type)
V, Vdot = quadratic_lyapunov_functions(P, f)
doa = estimate_doa(V, Vdot, 10, (-1, 1); ns=1e5, P=P)
ρskp, _ = LFI.skp_levelsurface(P, ops.A, A2=ops.A2, dims=(1, 2))
print_doa_summary(doa; ρskp=ρskp)

## Plot level surface convergence
fig1 = plot_cstar_convergence(doa.call)
display(fig1)

## Estimated DoA projections: x1-x2, x1-x9, x5-x7
fig2 = plot_doa_projection(
    (x) -> [-x[1] + 0.5 * x[2], -0.5 * x[1] - x[2]], doa, P, (1, 2), datasetting
)
display(fig2)

fig3 = plot_doa_projection(
    (x) -> [-x[1] - 0.1x[2]^2, -x[2]], doa, P, (1, 9), datasetting
)
display(fig3)

fig4 = plot_doa_projection(
    (x) -> [-x[1] + 0.1x[2]^2, -x[2]], doa, P, (5, 7), datasetting
)
display(fig4)

## Save the figures
SAVEFIG && save_figures(PLOTDIR,
    "cstar_convergence.png" => fig1,
    "estimated_doa_results_x1x2.png" => fig2,
    "estimated_doa_results_x1x9.png" => fig3,
    "estimated_doa_results_x5x7.png" => fig4,
)
