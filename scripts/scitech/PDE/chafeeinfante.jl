"""
LyapInf examples for the Chafee-Infante equation
"""

#############
## Packages
#############
using CairoMakie
using Kronecker
using LinearAlgebra
using ProgressMeter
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


#################################
## Chafee-Infante equation setup
#################################
Ω = (0.0, 1.0)
Nx = 2^7
dt = 1e-5
chafeeinfante = LnL.ChafeeInfanteModel(
    spatial_domain=Ω, time_domain=(0,4), Δx=(Ω[2] + 1/Nx)/Nx, Δt=dt, 
    diffusion_coeffs=0.1, nonlin_coeffs=0.3, BC=:periodic
)
options = LnL.LSOpInfOption(
    system=LnL.SystemStructure(
        is_lin=true,
        is_cubic=true,
        has_control=false,
        has_output=false,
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
        which_cubic_term="E",
    ),
)
rmax = 12
DS = options.data.DS # downsampling factor


##########################
## Generate training data
##########################
A, E = chafeeinfante.finite_diff_model(chafeeinfante, chafeeinfante.diffusion_coeffs, chafeeinfante.nonlin_coeffs)
op_chafeeinfante = LnL.Operators(A=A, E=E)
chafeeinfante.IC = 2 .+ 5*sin.((2*chafeeinfante.xspan.+1)*π).^2

num_IC = 2
Xall = Vector{Matrix{Float64}}(undef, num_IC)
Xdotall = Vector{Matrix{Float64}}(undef, num_IC)
X_sample = nothing

# Vary the Parameters
τs = 1.0:0.1:5.0
αs = 1.0:0.1:2.0
Ns = 1:5

klgrf = KLGRF()
@showprogress for i in 1:num_IC
    klgrf.τ = rand(τs); klgrf.α = rand(αs);
    N = rand(Ns)
    ui = klgrf(chafeeinfante.xspan, N, chafeeinfante.spatial_domain[2], 1)
    states = chafeeinfante.integrate_model(A, E, chafeeinfante.tspan, ui; const_stepsize=true, method=:EE)
    X_sample = states  # Save the last sample for later use
    tmp = states[:, 2:end]
    Xall[i] = tmp[:, 1:DS:end]  # downsample data
    tmp = (states[:, 2:end] - states[:, 1:end-1]) / chafeeinfante.Δt
    Xdotall[i] = tmp[:, 1:DS:end]  # downsample data
end
X = reduce(hcat, Xall)
R = reduce(hcat, Xdotall)

# Compute the POD basis from the training data
Vrmax = svd(X).U[:, 1:rmax]


## Plot the chafeeinfante' equation for verification
with_theme(ace_light) do
    fig = Figure(fontsize=20, size=(1300,500))
    ax1 = Axis3(fig[1, 1], xlabel="x", ylabel="t", zlabel="u(x,t)")
    surface!(ax1, chafeeinfante.xspan, chafeeinfante.tspan[1:DS:end], X_sample[:,1:DS:end])
    ax2 = Axis(fig[1, 2], xlabel="x", ylabel="t")
    hm = heatmap!(ax2, chafeeinfante.xspan, chafeeinfante.tspan[1:DS:end], X_sample[:,1:DS:end])
    Colorbar(fig[1, 3], hm)
    display(fig)
end