"""
Networked Van der Pol Oscillator Example
"""

##############
## Packages
##############
using CairoMakie
using Distributions: Uniform
using Kronecker
using LinearAlgebra


################
## My modules
################
using LiftAndLearn
using LyapunovFunctionInference
using UniqueKronecker
const LnL = LiftAndLearn
const LFI = LyapunovFunctionInference


################
## My functions
################ 
include("helper_functions/models.jl")
include("helper_functions/integrate_models.jl")  # load this before visualization.jl
include("helper_functions/visualization.jl")
include("helper_functions/generate_ic.jl")


#############
## CONSTANTS
#############
SAVEFIG = true


#################
## Generate Data
#################
# Set the parameters for networked Van der Pol oscillator
N = 10
rng = seed!(123)  # default seed 123
Z = rand(rng, Uniform(-0.1,0.1), N, N)
μ = rand(rng, Uniform(0.5,2.5), N)

# Set the adjacency matrix
# Ad = zeros(N,N)
# Ad[1,6] = 1
# Ad[2,[3,9]] .= 1
# Ad[3,[4,7,8]] .= 1
# Ad[4,10] = 1
# Ad[5,7] = 1
# Ad[6,[2,9]] .= 1
# Ad[7,[5,8]] .= 1
# Ad[8,[6,10]] .= 1
# Ad[9,[1,2,4]] .= 1
# Ad[10,[3,5]] .= 1

Ad = rand(rng, 0:1, N, N)

# Get the operators
ops = NetworkedVanDerPol(μ, Z, Ad)  # Get the operators

## Define the data settings
datasetting = DataSetting(
    N=2*N,                   # dimension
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

# Get the initial conditions within some ball of radius 1.0
R = 1.0
angle_choices = range(0, stop=2π, length=9)[1:end-1]
ics = Vector{Float64}[]
for i in 1:datasetting.num_ic
    ic = Float64[]
    for j in 1:N
        θ = 2π * rand(angle_choices)
        foo = R * cos(θ)
        bar = R * sin(θ)
        push!(ic, foo)
        push!(ic, bar)
    end
    push!(ics, ic)
end
datasetting.ICs = ics
X, Xdot = generate_data(datasetting, ops)  # Generate the data
@info "Total number of data points: $(size(X,2))"


##################################
## Plot the data for sanity check
##################################
fig0 = Figure()
ax = Axis(fig0[1, 1])
tspan = (datasetting.ti:datasetting.dt:datasetting.tf)[1:datasetting.DS:end]
for i in 1:2N
    lines!(ax, tspan, X[i,1:length(tspan)], linewidth=2)
end
hidedecorations!(ax)
hidespines!(ax, :t, :r)
display(fig0)

##
fig0 = Figure()
ax = Axis(fig0[1, 1])
tspan = (datasetting.ti:datasetting.dt:datasetting.tf)[1:datasetting.DS:end]
for i in 1:N
    lines!(ax, X[2*(i-1)+1,1:length(tspan)], X[2i,1:length(tspan)], linewidth=2)
end
display(fig0)


####################
## LyapInf settings
####################
lyapinf_options = LFI.LyapInfOptions(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    assume_nonorthogonal=false,
)


###########################
## Infer Lyapunov function
###########################
P, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Qi=0.01I(2*N))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)
ρskp, _ = LFI.skp_levelsurface(P, ops.A, A2=ops.A2, A3=ops.A3, dims=(1,2,3))


##############################
## Optimize the level surface
##############################
## Compute the level surface for the networked system
cstar1, cstar2 = 0.0, Inf
x_sample = nothing
V = (x) -> x' * P * x
Vdot = (x) -> 2*x' * P * ops.A * x + 2*x' * P * ops.A2u * ⊘(x,2) + 2*x' * P * ops.A3u * ⊘(x,3)
for i in 1:N
    # Sample from entire 20D state space
    cstar1, cstar2 = LFI.sample_maxlevelsurface(
        V, Vdot, 1e6, 2N, (-4.0,4.0);
        method="memory", history=false,
        initial_cstars=[cstar1, cstar2]
    )

    # Sample from the coordinate plane for subsystem i
    cstar1, cstar2 = LFI.sample_maxlevelsurface(
        V, Vdot, 1e6, 2N,
        [j ∈ [2i-1,2i] ? (-1.5,1.5) : (0,eps()) for j in 1:2N]; 
        method="memory", history=false, uniform_state_space=false,
        initial_cstars=[cstar1, cstar2]
    )
    @info "Optimized level surface for subsystem $(i): $(cstar1)"
end
cstar = cstar1

####################################################################
## Plot level surface convergence and SoAs for non-intrusive method
####################################################################
idx = 10  # Choose the subsystem to plot
f = (x) -> [-x[2], x[1] - μ[idx]*(1-x[1]^2)*x[2]]
Vdot = (x) -> 2*x' * P[2idx-1:2idx,2idx-1:2idx] * f(x)
fig1 = plot_doa_results(
    f, cstar, x_sample, P[2idx-1:2idx,2idx-1:2idx], Vdot, (-4,4), (-4,4);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title=L"Subsystem %$(idx): $(x_{%$(idx)1},x_{%$(idx)2})$", dims="N",
    with_samples=false, with_training_data=false, training_data=X,
    with_Vdot_area=false, with_streamplot=true, 
    integration_params=(
        f, datasetting.ti, datasetting.tf, 
        datasetting.dt, "N",
    ),
    sample_true_doa=true, rr=0.1, sample_width=0.05, 
    analytical_doa=1, mz=10, with_ball=false, 
    with_colorbar=false, axis_labels=[L"x_{%$(idx)1}", L"x_{%$(idx)2}"]
)
display(fig1)

############################################
## Plot all estimated domain of attractions
############################################
fig2 = plot_all_subsystems(
    N, P, 
    Function[(x) -> [-x[2], x[1] - μ[i]*(1-x[1]^2)*x[2]] for i in 1:N],
    cstar,
    (
        datasetting.ti, datasetting.tf, datasetting.dt, "N"
    ), 
    (-4,4), (-4,4); sample_width=0.05, mz=10
)

####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/networked_van_der_pol/subsystem10_20D.png", fig1)
    save("scripts/ODE/plot/networked_van_der_pol/all_subsystems_20D.png", fig2)
end


####################
## Plot the network
####################
using Graphs
using GraphMakie
using GraphMakie.NetworkLayout

for i in 1:N 
    Ad[i,i] = 0
end

g = SimpleDiGraph(Ad)
f, ax, p = graphplot(g;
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
resize!(f.scene, 600, 600)
hidedecorations!(ax); hidespines!(ax)
ax.aspect = DataAspect()
display(f)
save("./scripts/ODE/plot/networked_van_der_pol/network.png", f)