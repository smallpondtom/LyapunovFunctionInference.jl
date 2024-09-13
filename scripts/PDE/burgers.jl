"""
LyapInf examples for the Burgers' equation
"""

#############
## Packages
#############
using CairoMakie
using Kronecker
using LinearAlgebra
import HSL_jll

###############
## My modules
###############
using LiftAndLearn
using LyapunovFunctionInference
const LnL = LiftAndLearn
const LFI = LyapunovFunctionInference

################
## My functions
################
include("utilities/grf.jl")
include("utilities/plot_theme.jl")
include("utilities/plotting.jl")
include("utilities/verfication.jl")


###############
## Setup 
###############
# First order Burger's equation setup
Ω = (0.0, 1.0)
Nx = 2^7; dt = 1e-4
burgers = LnL.BurgersModel(
    spatial_domain=Ω, time_domain=(0.0, 1.0), Δx=(Ω[2] + 1/Nx)/Nx, Δt=dt,
    diffusion_coeffs=0.05, BC=:periodic, conservation_type=:NC
)

# Reduced dimensions and OpInf options
rmin = 1  # min dimension
rmax = 12  # max dimension

options = LnL.LSOpInfOption(
    system=LnL.SystemStructure(
        state=[1,2],
    ),
    vars=LnL.VariableStructure(
        N=1,
    ),
    data=LnL.DataStructure(
        Δt=dt,
        deriv_type="SI",
        DS=10,
    ),
    optim=LnL.OptimizationSetting(
        verbose=true,
    ),
)

# Downsampling rate
DS = options.data.DS
Tdim_ds = size(1:DS:burgers.time_dim, 1)  # downsampled time dimension


###########################################################
## Generate initial condition from a Gaussian random field
###########################################################
τ = 1
α = 1
klgrf = KLGRF(τ=τ, α=α, BC="P")

## Plot initial conditions
with_theme(ace_light) do
    fig = Figure(fontsize=20, size=(700,400))
    ax = Axis(fig[1,1], xlabel="x", ylabel="u(x,0)", title=L"GRF: $\tau=%$τ, ~\alpha=%$α$")
    lines = []
    labels = []
    for n in [1, 5, 10, 20, 50, 100]
        ui = klgrf(burgers.xspan, n, burgers.spatial_domain[2], 1e8)
        ln = lines!(ax, burgers.xspan, ui)
        push!(lines, ln)
        push!(labels, "N = $n")
    end
    Legend(fig[1,2], lines, labels)
    display(fig)
end


################################
## Generate the training data
################################
A, F = burgers.finite_diff_model(burgers, burgers.diffusion_coeffs)
op_fom = LnL.Operators(A=A, A2u=F)
num_IC = 40
Xall = Vector{Matrix{Float64}}(undef, num_IC)
Xdotall = Vector{Matrix{Float64}}(undef, num_IC)
X_sample = nothing

# Vary the Parameters
τs = 1.0:0.1:5.0
αs = 1.0:0.1:2.0
Ns = 1:5

for i in 1:num_IC
    klgrf.τ = rand(τs); klgrf.α = rand(αs);
    N = rand(Ns)
    ui = klgrf(burgers.xspan, N, burgers.spatial_domain[2], 1)
    states = burgers.integrate_model(A, F, burgers.tspan, ui)
    X_sample = states  # Save the last sample for later use
    tmp = states[:, 2:end]
    Xall[i] = tmp[:, 1:DS:end]  # downsample data
    tmp = (states[:, 2:end] - states[:, 1:end-1]) / burgers.Δt
    Xdotall[i] = tmp[:, 1:DS:end]  # downsample data
    @info "Loop #$i of generating training data"
end
X = reduce(hcat, Xall)
R = reduce(hcat, Xdotall)

# Compute the POD basis from the training data
Vrmax = svd(X).U[:, 1:rmax]


## Plot the Burgers' equation for verification
with_theme(ace_light) do
    fig = Figure(fontsize=20, size=(1300,500))
    ax1 = Axis3(fig[1, 1], xlabel="x", ylabel="t", zlabel="u(x,t)")
    surface!(ax1, burgers.xspan, burgers.tspan, X_sample)
    ax2 = Axis(fig[1, 2], xlabel="x", ylabel="t")
    hm = heatmap!(ax2, burgers.xspan, burgers.tspan, X_sample)
    Colorbar(fig[1, 3], hm)
    display(fig)
end


#####################################
## Compute the intrusive POD model
#####################################
op_int = LnL.pod(op_fom, Vrmax, options.system)


#####################################
## Compute the OpInf model
#####################################
# op_inf = LnL.inferOp(X, zeros(Tdim_ds,1), zeros(Tdim_ds,1), Vrmax, Vrmax' * R, opinf_options)


#####################################
## Intrusive LyapInf for POD model
#####################################
ds2= 1  # another downsampling for lyapinf
lyapinf_options = LFI.LyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    α=1.0e-4,
    assume_nonorthogonal=true,
    # opt_max_iter=10,
    # δJ=1e-3,
    # β=1e-8
)
P1, Q1, cost1, ∇cost1 = LFI.lyapinf(op_int, Vrmax' * X[:,1:ds2:end], lyapinf_options; Qi=0.01I(rmax))

## 
foo = -(op_int.A' * P1' + P1 * op_int.A)
eigvals(foo)


###############################
## Compute the stability radii
###############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P1)
ρskp_r = Float64[]
for r in 1:rmax
    ρskp, _ = LFI.skp_levelsurface(P1[1:r, 1:r], op_int.A[1:r, 1:r], H=LnL.extractH(op_int.H, r), dims=(1,2))  # SKP level surface
    push!(ρskp_r, ρskp)
end


#####################################
## Compute optimal max level surface
#####################################
cstar1_r, ρstar1_r = Float64[], Float64[]
for r in 1:rmax
    tmp = LnL.Operators(A=op_int.A[1:r, 1:r], H=LnL.extractH(op_int.H, r))
    cstar1 = LFI.opt_maxlevelsurface(tmp, P1[1:r, 1:r], (1,2); verbose=false)
    ρstar1 = sqrt(cstar1) * ρmin  # optimized level surface
    push!(cstar1_r, cstar1)
    push!(ρstar1_r, ρstar1)
end


######################################################
## Plot the stability radii for POD model and LyapInf
######################################################
fig1 = plot_stability_radii(ρskp_r, ρstar1_r, rmin:rmax, ace_light) 


#####################################
## Intrusive LyapInf for OpInf model
#####################################
# P_inf, Q_inf, cost, ∇cost = LFI.Int_LyapInf(op_inf, Vrmax' * X[:,1:ds2:end], int_lyapinf_options)


#####################################
## Non-intrusive LyapInf
#####################################
ds2= 1  # another downsampling for lyapinf
nilyapinf_options = LFI.NILyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    α=1.0e-4,
    β=1.0e-2,
    opt_max_iter=10,
    # δJ=1e-5,
)
P2, Q2, cost2, ∇cost2 = LFI.nilyapinf(Vrmax' * X[:,1:ds2:end], Vrmax' * R[:,1:ds2:end], nilyapinf_options; Qi=0.01I(rmax))

## 
foo = -(op_int.A' * P2 + P2 * op_int.A)
eigen(foo).values


###############################
## Compute the stability radii
    j###############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)
ρskp_r = Float64[]
for r in 1:rmax
    ρskp, _ = LFI.skp_levelsurface(P2[1:r, 1:r], op_int.A[1:r, 1:r], H=LnL.extractH(op_int.H, r), dims=(1,2))  # SKP level surface
    push!(ρskp_r, ρskp)
end


#####################################
## Compute optimal max level surface
#####################################
cstar2_r, ρstar2_r = Float64[], Float64[]
for r in 1:rmax
    tmp = LnL.Operators(A=op_int.A[1:r, 1:r], H=LnL.extractH(op_int.H, r))
    cstar2 = LFI.opt_maxlevelsurface(tmp, P2[1:r, 1:r], (1,2); verbose=false)
    ρstar2 = sqrt(cstar2) * ρmin  # optimized level surface
    push!(cstar2_r, cstar2)
    push!(ρstar2_r, ρstar2)
end


########################################################
## Plot the stability radii for POD model and NILyapInf
########################################################
fig1 = plot_stability_radii(ρskp_r, ρstar2_r, rmin:rmax, ace_light) 


###############################
## Verify the stability radius
###############################
fig2 = verify_stability_radius(
    ρstar1_r[end], [op_int.A, op_int.F], Vrmax, burgers.tspan, burgers.xspan,
    Dict(:τ=>1:0.1:5, :α=>0.1:0.1:2.0, :N=>1:10, :σ=>1:15), 
    klgrf, burgers.integrate_model, ace_light;
    max_iter=1000, radius_factor=nothing, 
)

