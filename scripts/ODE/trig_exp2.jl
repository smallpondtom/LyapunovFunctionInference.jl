"""
Nonlinear model by Chesi (original version)
"""

##############
## Packages
##############
using CairoMakie
using DelimitedFiles: writedlm, readdlm
using Kronecker
using LinearAlgebra
import Parameters: @with_kw
import Random: rand, rand!
import DifferentialEquations: solve, ODEProblem, RK4
import HSL_jll


################
## My modules
################
using LiftAndLearn
using LyapunovFunctionInference
const LnL = LiftAndLearn
const LFI = LyapunovFunctionInference


################
## My functions
################ 
include("helper_functions/models.jl")
include("helper_functions/integrate_models.jl")  # load this before visualization.jl
include("helper_functions/visualization.jl")


##########
## CONSTS
##########
SAMPLE = true
SAVEFIG = true
IMPORTDATA = true  # To reproduce the results in paper, set this to true
SAVEDATA = false    # To reproduce the results in paper, set this to false
FIXED_IC = false


#################
## Generate Data
#################
f = TrigExp2()  # Get the operators
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=30,              # number of initial conditions
    ti=0.0, tf=10.0,        # initial and final time
    dt=0.01,               # time step
    DS=1,                 # down-sampling
    x0_bnds=(-3.0, 3.0),    # initial condition bounds
    model_type="N",          # model type
    keep_unstable=true,
    filter_tol=3.0,
)
if IMPORTDATA
    global X = readdlm("scripts/ODE/data/trig_exp2/X.csv", ',')
    global Xdot = readdlm("scripts/ODE/data/trig_exp2/Xdot.csv", ',')
else
    if FIXED_IC
        # θ = range(0, stop=2π*(1-1/datasetting.num_ic), length=datasetting.num_ic)
        # datasetting.ICs = [3.0 * [cos(θ[i]), sin(θ[i])] for i in 1:datasetting.num_ic]

        datasetting.ICs = [[3.0, -3.0], [-3.0, 3.0], [3.0, 3.0], [-3.0, -3.0]]
        for rr in 2.0:0.5:3.0
            δ = 8*rr / datasetting.num_ic
            zi = 0:δ:(8*rr-δ)
            xi = (-rr .+ zi).*(0 .<= zi .< 2*rr) .+ rr * (2*rr .<= zi .< 4*rr) .+ (rr + 4*rr .- zi) .* (4*rr .<= zi .< 6*rr) .+ -rr * (6*rr .<= zi .<= 8*rr)
            yi = rr * (0 .<= zi .< 2*rr) .+ (rr .- zi .+ 2*rr) .* (2*rr .<= zi .< 4*rr) .+ -rr * (4*rr .<= zi .< 6*rr) .+ (-rr - 6*rr .+ zi) .* (6*rr .<= zi .<= 8*rr)
            for i in eachindex(xi)
                push!(datasetting.ICs, [xi[i], yi[i]])
            end
        end
        datasetting.num_ic = length(datasetting.ICs)
        global X, Xdot = generate_data(datasetting, f)  # Generate the data
    else
        global X, Xdot = generate_data(datasetting, f)  # Generate the data
    end
end

## Save the data
if SAVEDATA
    writedlm("scripts/ODE/data/trig_exp2/X.csv", X, ",")
    writedlm("scripts/ODE/data/trig_exp2/Xdot.csv", Xdot, ",")
end


#################
## Plot the data
#################
fig0 = Figure()
ax = Axis(fig0[1, 1])
tspan = (datasetting.ti:datasetting.dt:datasetting.tf)[1:datasetting.DS:end]
lines!(ax, tspan, X[1,1:length(tspan)], color=:blue, linewidth=2)
lines!(ax, tspan, X[2,1:length(tspan)], color=:red, linewidth=2)
hidedecorations!(ax)
hidespines!(ax, :t, :r)
display(fig0)


##################################################
## Compute the Lyapunov function using NI-LyapInf
##################################################
lyapinf_options = LFI.NILyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
)
P2, Q, cost, ∇cost = LFI.nilyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2), Qi=0.1I(2))


##############################
## Compute the surface levels
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)


####################################
## Sample the maximum level surface
####################################
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * f(x)
cstar, call, x_sample = LFI.sample_maxlevelsurface(
    V2, Vdot2, 1e5, 2, (-5,5); method="memory", history=true, 
)

## Print the results
ρstar = sqrt(cstar) * ρmin
println("Optimal max level surface: ", cstar)
println("Non-optimized stability radius from NILyapInf: ", ρmin)
println("Optimal max stability radius from NILyapInf: ", ρstar)


###########################################
## Plot surface level convergence and SoAs 
###########################################
fig11 = plot_cstar_convergence(call)
fig12 = plot_doa_results(
    f, cstar, x_sample, P2[1:2,1:2], Vdot2, (-3,3), (-3,3);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="E4: NILyapInf",
    with_samples=false, dims="N", with_training_data=true, training_data=X,
    integration_params=(f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1, analytical_doa=1
)
display(fig11)
display(fig12)


####################################
## Verify the DoA using Monte Carlo
####################################
 ρmc, fig13 = verify_doa(
    ρstar,
    (f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type), 
    (-3,3), 5000; M=1.0, dim=datasetting.N
)
display(fig13)


####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/trig_exp2/data.png", fig0)
    save("scripts/ODE/plot/trig_exp2/nonintrusive.png", fig12)
    save("scripts/ODE/plot/trig_exp2/verify.png", fig13)
end

