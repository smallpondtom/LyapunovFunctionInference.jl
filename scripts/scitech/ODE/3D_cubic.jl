# A stable 3D cubic model

## Packages
using GLMakie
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
PLOTDIR = joinpath(@__DIR__, "plot", "3D_cubic")

## Generate data
ops = Stable3D()  # Get the operators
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
X, Xdot = generate_data(datasetting, ops)
@info "Total number of data points: $(size(X,2))"

## Infer Lyapunov function
P, Q, _, _ = infer_lyapunov(X, Xdot; Qi=1.0I(3), extra_iter=3)

## Estimate the DoA
f = model_dynamics(ops, datasetting.model_type)
V, Vdot = quadratic_lyapunov_functions(P, f)
doa = estimate_doa(V, Vdot, 3, (-3.0, 3.0); ns=1e5, P=P)
ρskp, _ = LFI.skp_levelsurface(P, ops.A, A2=ops.A2, A3=ops.A3, dims=(1, 2, 3))
print_doa_summary(doa; ρskp=ρskp)

## 3D + 2D cross-sections
fig1 = plot_combine_3d(
    doa.cstar, doa.ρstar, P, Vdot, (-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0),
    ([ops.A, ops.A2u, ops.A3u], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    15000; meshsize=2.0e-2, ax2title=L"3D Cubic$$", dims="QC", dim=3, δ=0.1,
    views=[0.0, 0.8pi, 0.05pi],
)
display(fig1)

## 2D cross-sections
fig2 = plot_3d_crosssections(
    doa.cstar, doa.ρstar, P, Vdot, (-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0),
    ([ops.A, ops.A2u, ops.A3u], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    15000; meshsize=2.0e-2, ax2title=L"3D Cubic$$", dims="QC", dim=3, δ=0.1,
    f=[
        (x) -> [-x[1], -x[2] - x[1] * x[2]],
        (x) -> [-x[1], -x[2]],
        (x) -> [-x[1], -x[2]],
    ]
)
display(fig2)

## 2D cross-sections + 3 x 3D views
fig3 = plot_3d_crosssections2(
    doa.cstar, doa.ρstar, P, Vdot, (-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0),
    ([ops.A, ops.A2u, ops.A3u], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    1000; meshsize=2.0e-2, ax2title=L"3D Cubic$$", dims="QC", dim=3, δ=0.1,
    f=[
        (x) -> [-x[1], -x[2] - x[1] * x[2]],
        (x) -> [-x[1], -x[2]],
        (x) -> [-x[1], -x[2]],
    ],
    views=[
        [0.0, 0.89pi, 0.05pi],
        [0.0, pi, 0],
        [0.0, 1.4pi, 0.1pi],
    ],
    cmap=:Wistia
)
display(fig3)

## Save the figures
SAVEFIG && save_figures(PLOTDIR,
    "3d_summary.png" => fig1,
    "crosssections.png" => fig2,
    "crosssections_and_3d.png" => fig3,
)
