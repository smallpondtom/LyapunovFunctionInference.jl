"""
LyapInf examples for the Kuramoto-Sivashinsky equation
"""

#############
## Packages
#############
using CairoMakie
using Distributions: Uniform
using Kronecker
using LinearAlgebra
using Random: randn
using ProgressMeter
import Parameters: @with_kw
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
Ω = (0.0, 22.0); dt = 1e-2; L = Ω[2] - Ω[1]; N = 2^8
kse = LnL.KuramotoSivashinskyModel(
    spatial_domain=Ω, time_domain=(0.0, 300.0), diffusion_coeffs=1.0,
    Δx=(Ω[2] - 1/N)/N, Δt=dt, conservation_type=:NC
)

options = LnL.LSOpInfOption(
    system=LnL.SystemStructure(
        is_lin=true,
        is_quad=true,
        has_output=true,
    ),
    vars=LnL.VariableStructure(
        N=1,
    ),
    data=LnL.DataStructure(
        Δt=dt,
        DS=100,
    ),
    optim=LnL.OptimizationSetting(
        verbose=true,
    ),
)
DS = 100  # downsample rate of data
Tdim_ds = size(1:DS:kse.time_dim, 1)  # downsampled time dimension
rmax = 12


##########################
## Generate training data
##########################
A, F = kse.finite_diff_model(kse, kse.diffusion_coeffs)
op_kse = LnL.Operators(A=A, F=F)

num_IC = 5
Xall = Vector{Matrix{Float64}}(undef, num_IC)
Xdotall = Vector{Matrix{Float64}}(undef, num_IC)
X_sample = nothing

# Vary the Parameters
τs = 1.0:0.1:5.0
αs = 1.0:0.1:2.0
Ns = 1:5

## Generate 
klgrf = KLGRF()
@showprogress for i in 1:num_IC
    klgrf.τ = rand(τs); klgrf.α = rand(αs);
    N = rand(Ns)
    ui = klgrf(kse.xspan, N, kse.spatial_domain[2], 1)
    states = kse.integrate_model(A, F, kse.tspan, ui)
    X_sample = states  # Save the last sample for later use
    tmp = states[:, 2:end]
    Xall[i] = tmp[:, 1:DS:end]  # downsample data
    tmp = (states[:, 2:end] - states[:, 1:end-1]) / kse.Δt
    Xdotall[i] = tmp[:, 1:DS:end]  # downsample data
end
X = reduce(hcat, Xall)
R = reduce(hcat, Xdotall)

# Compute the POD basis from the training data
Vrmax = svd(X).U[:, 1:rmax]
GC.gc()

## Plot the kse's equation for verification
with_theme(ace_light) do
    fig = Figure(fontsize=20, size=(1300,500))
    ax1 = Axis3(fig[1, 1], xlabel="t", ylabel="x", zlabel="u(x,t)")
    surface!(ax1, kse.tspan[1:DS:end], kse.xspan, X_sample[:, 1:DS:end]')
    ax2 = Axis(fig[1, 2], xlabel="t", ylabel="x")
    hm = heatmap!(ax2, kse.tspan[1:DS:end], kse.xspan, X_sample[:, 1:DS:end]')
    Colorbar(fig[1, 3], hm)
    display(fig)
end


#####################################
## Compute the intrusive POD model
#####################################
op_int = LnL.pod(op_kse, Vrmax, options)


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
    α=1.0e-2,
)
P1, Q1, cost1, ∇cost1 = LFI.lyapinf(op_int, Vrmax' * X[:,1:ds2:end], lyapinf_options; Qi=0.001I(rmax))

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