# Networked Van der Pol oscillator example

## Packages
using CairoMakie
using Distributions: Uniform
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
PLOTDIR = joinpath(@__DIR__, "plot", "networked_van_der_pol")
N = 10  # number of oscillators

## Routine functions
# Initial conditions with each oscillator on a circle of radius R
function networked_radial_ic(num_ic, N, R)
    angle_choices = range(0, stop=2π, length=9)[1:end-1]
    ics = Vector{Float64}[]
    for _ in 1:num_ic
        ic = Float64[]
        for _ in 1:N
            θ = 2π * rand(angle_choices)
            push!(ic, R * cos(θ))
            push!(ic, R * sin(θ))
        end
        push!(ics, ic)
    end
    return ics
end

# Optimize the level surface by alternating samples over the full state space
# and over each subsystem's coordinate plane
function optimize_level_networked(V, Vdot, N; ns=1e6)
    cstar1, cstar2 = 0.0, Inf
    for i in 1:N
        # Sample from the entire 2N-dimensional state space
        cstar1, cstar2 = LFI.sample_maxlevelsurface(
            V, Vdot, ns, 2N, (-4.0, 4.0);
            method="memory", history=false,
            initial_cstars=[cstar1, cstar2]
        )

        # Sample from the coordinate plane for subsystem i
        cstar1, cstar2 = LFI.sample_maxlevelsurface(
            V, Vdot, ns, 2N,
            [j ∈ [2i - 1, 2i] ? (-1.5, 1.5) : (0, eps()) for j in 1:2N];
            method="memory", history=false, uniform_state_space=false,
            initial_cstars=[cstar1, cstar2]
        )
        @info "Optimized level surface for subsystem $(i): $(cstar1)"
    end
    return cstar1
end

# Plot the network graph
function plot_network(Ad, N)
    g = SimpleDiGraph(Ad)
    fig, ax, _ = graphplot(g;
        layout=Shell(),
        ilabels=[L"N_{%$i}" for i in 1:N],
        ilabels_fontsize=30,
        ilabels_color=:white,
        arrow_shift=:end,
        arrow_size=30,
        node_color=:black,
        node_size=50.0,
        edge_color=:black,
        edge_width=3.0
    )
    resize!(fig.scene, 600, 600)
    hidedecorations!(ax)
    hidespines!(ax)
    ax.aspect = DataAspect()
    return fig
end

## Generate data
# Set the parameters for the networked Van der Pol oscillator
rng = seed!(123)  # default seed 123
Z = rand(rng, Uniform(-0.1, 0.1), N, N)
μ = rand(rng, Uniform(0.5, 2.5), N)
Ad = rand(rng, 0:1, N, N)  # adjacency matrix
ops = NetworkedVanDerPol(μ, Z, Ad)  # Get the operators

datasetting = DataSetting(
    N=2 * N,                 # dimension
    num_ic=80,               # number of initial conditions
    ti=0.0, tf=10.0,         # initial and final time
    dt=0.01,                 # time step
    DS=1,                    # down-sampling
    x0_bnds=(-3.0, 3.0),     # initial condition bounds
    model_type="QC",         # model type
    keep_unstable=true,
    approx_derivative=false,
    filter_tol=3.0
)
datasetting.ICs = networked_radial_ic(datasetting.num_ic, N, 1.0)
X, Xdot = generate_data(datasetting, ops)
@info "Total number of data points: $(size(X,2))"

## Plot the data for sanity check
fig0a = plot_training_trajectories(X, datasetting)
display(fig0a)

fig0b = plot_training_phase_portrait(X, datasetting; pairs=[(2i - 1, 2i) for i in 1:N])
display(fig0b)

## Infer Lyapunov function
P, Q, _, _ = infer_lyapunov(X, Xdot; Qi=0.01I(2 * N), extra_iter=3)

## Compute the level surfaces
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)
ρskp, _ = LFI.skp_levelsurface(P, ops.A, A2=ops.A2, A3=ops.A3, dims=(1, 2, 3))

## Optimize the level surface
f = model_dynamics(ops, datasetting.model_type)
V, Vdot = quadratic_lyapunov_functions(P, f)
cstar = optimize_level_networked(V, Vdot, N)

## Plot the estimated DoA for one subsystem
idx = 10  # Choose the subsystem to plot
fsub = (x) -> [-x[2], x[1] - μ[idx] * (1 - x[1]^2) * x[2]]
Psub = P[2idx-1:2idx, 2idx-1:2idx]
Vdotsub = (x) -> 2 * (x' * Psub * fsub(x))
fig1 = plot_doa_results1(
    fsub, cstar, nothing, Psub, Vdotsub, (-4, 4), (-4, 4);
    heatmap_lb=-1e5, meshsize=1e-2,
    ax2title=L"Subsystem %$(idx): $(x_{%$(idx)1},x_{%$(idx)2})$", dims="N",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=false, with_streamplot=true,
    integration_params=(
        fsub, datasetting.ti, datasetting.tf,
        datasetting.dt, "N",
    ),
    sample_true_doa=true, rr=0.1, sample_width=0.05,
    analytical_doa=1, mz=10, with_ball=false,
    with_colorbar=false, axis_labels=[L"x_{%$(idx)1}", L"x_{%$(idx)2}"]
)
display(fig1)

## Plot all estimated domains of attraction
fig2 = plot_all_subsystems(
    N, P,
    Function[(x) -> [-x[2], x[1] - μ[i] * (1 - x[1]^2) * x[2]] for i in 1:N],
    cstar,
    (
        datasetting.ti, datasetting.tf, datasetting.dt, "N"
    ),
    (-4, 4), (-4, 4); sample_width=0.05, mz=10
)
display(fig2)

## Save the figures
SAVEFIG && save_figures(PLOTDIR,
    "subsystem10_20D.png" => fig1,
    "all_subsystems_20D.png" => fig2,
)

## Plot the network
using Graphs
using GraphMakie
using GraphMakie.NetworkLayout

fig3 = plot_network(Ad, N)
display(fig3)
SAVEFIG && save_figures(PLOTDIR, "network.png" => fig3)
