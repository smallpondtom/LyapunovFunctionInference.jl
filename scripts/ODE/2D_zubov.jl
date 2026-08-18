# Zubov's 2D system example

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
PLOTDIR = joinpath(@__DIR__, "plot", "2D_zubov")

## Routine functions
# Analytical DoA boundary of the 2D Zubov system: x2 = 1/x1
function zubov2d_analytical_doa()
    boundary = hcat(
        vcat(-4:0.1:-0.1, 0.1:0.1:4),
        vcat(1 ./ collect(-4.0:0.1:-0.1), 1 ./ collect(0.1:0.1:4))
    )
    x_data = vcat(
        collect(-4.0:0.05:0.20), collect(0.25:0.05:4.0),
        4 * ones(85), collect(4:-0.05:-0.25),
        collect(-0.20:-0.05:-4.0), -4 * ones(85)
    )
    y_data = vcat(
        4 * ones(85), 1 ./ collect(0.25:0.05:4.0),
        collect(0.20:-0.05:-4.0), -4 * ones(86),
        1 ./ collect(-0.20:-0.05:-4.0), collect(-0.20:0.05:4.0)
    )
    poly_points = [(x_data[i], y_data[i]) for i in eachindex(x_data)]
    return boundary, poly_points
end

## Generate data
ops = Zubov2D()  # Get the operators
datasetting = DataSetting(
    N=2,                  # dimension
    num_ic=50,            # number of initial conditions
    ti=0.0, tf=5.0,       # initial and final time
    dt=0.001,             # time step
    DS=1,                 # down-sampling
    x0_bnds=(-4.0, 4.0),  # initial condition bounds
    model_type="C",       # model type
    keep_unstable=true,
    filter_tol=4,
    approx_derivative=false,
)
datasetting.ICs, datasetting.num_ic = radial_ic(4.0, datasetting.num_ic)
X, Xdot = generate_data(datasetting, ops)

## Infer Lyapunov function
P, Q, _, _ = infer_lyapunov(X, Xdot; Pi=1.0I(2), opt_max_iter=10, extra_iter=3)

## Estimate the DoA
f = model_dynamics(ops, datasetting.model_type)
V, Vdot = quadratic_lyapunov_functions(P, f)
doa = estimate_doa(V, Vdot, 2, (-5, 5); ns=1e5, P=P)
ρskp, _ = LFI.skp_levelsurface(P, ops.A, A3=ops.A3, dims=(1, 3))
print_doa_summary(doa; ρskp=ρskp)

## Plot level surface convergence and estimated DoA
fig1 = plot_cstar_convergence(doa.call)
display(fig1)

analytical_doa, poly_points = zubov2d_analytical_doa()
fig2 = plot_doa_results1(
    ops, doa.cstar, nothing, P, Vdot, (-4, 4), (-4, 4);
    heatmap_lb=-30, meshsize=1e-2, ax2title="2D Zubov", dims="C",
    with_samples=false, with_training_data=false, training_data=X,
    analytical_doa=analytical_doa, poly_points=poly_points,
    with_Vdot_area=false, with_streamplot=true, with_colorbar=false,
    with_ball=false
)
display(fig2)

## Save the figures
SAVEFIG && save_figures(PLOTDIR,
    "cstar_convergence.png" => fig1,
    "estimated_doa_results.png" => fig2,
)
