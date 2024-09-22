"""
Networked Van der Pol Oscillator Example
"""

##############
## Packages
##############
using CairoMakie
using DelimitedFiles: writedlm, readdlm
using Distributions: Uniform
using Kronecker
using LinearAlgebra
import Parameters: @with_kw
import Random: rand, rand!, seed!
import DifferentialEquations: solve, ODEProblem, RK4
import HSL_jll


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
SAMPLE = true
SAVEFIG = true
SAVEDATA = false  
IMPORTDATA = false 
FIXED_IC = false


#################
## Generate Data
#################
# Set the parameters for networked Van der Pol oscillator
N = 10
rng = seed!(123)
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

## Save the data
if SAVEDATA
    writedlm("./scripts/ODE/data/networked_van_der_pol/X.csv", X, ",")
    writedlm("./scripts/ODE/data/networked_van_der_pol/Xdot.csv", Xdot, ",")
end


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


#########################
## Non-Intrusive LyapInf
#########################
lyapinf_options = LFI.NILyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    assume_nonorthogonal=false,
)
P2, Q, _, _ = LFI.nilyapinf(X, Xdot, lyapinf_options; Qi=0.01I(2*N))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)
ρskp, _ = LFI.skp_levelsurface(P2, ops.A, A2=ops.A2, dims=(1,2))


##############################
## Optimize the level surface
##############################
cstar2, call, x_sample = zeros(N), nothing, nothing
for idx in 1:N
    f = (x) -> [-x[2], x[1] - μ[idx]*(1-x[1]^2)*x[2]]
    V2 = (x) -> x' * P2[2idx-1:2idx,2idx-1:2idx] * x
    Vdot2 = (x) -> 2*x' * P2[2idx-1:2idx,2idx-1:2idx] * f(x)

    if SAMPLE
        cstar2[idx] = LFI.sample_maxlevelsurface(
            V2, Vdot2, 1e5, 2, (-1.5,1.5); method="memory", history=false,
        )
    else
        # This needs debugging
        cstar2[idx] = LFI.opt_maxlevelsurface(ops, P2, (1,2,3); verbose=true)
    end
    @info "Optimized level surface for subsystem $(idx): $(cstar2[idx])"
end


####################################################################
## Plot level surface convergence and SoAs for non-intrusive method
####################################################################
# From the array of cstar2 choose best cstar value
cstar = 0.017
# x11-x12
idx = 6
f = (x) -> [-x[2], x[1] - μ[idx]*(1-x[1]^2)*x[2]]
Vdot2 = (x) -> 2*x' * P2[2idx-1:2idx,2idx-1:2idx] * f(x)

fig1 = plot_doa_results(
    f, cstar, x_sample, P2[2idx-1:2idx,2idx-1:2idx], Vdot2, (-4,4), (-4,4);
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


####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/networked_van_der_pol/subsystem6_20.png", fig1)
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