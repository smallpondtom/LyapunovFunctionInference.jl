"""
Nonlinear pendulum model
"""

##############
## Packages
##############
using CairoMakie
using DelimitedFiles: writedlm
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
IMPORTDATA = false
SAVEDATA = false
FIXED_IC = true
SAVEFIG = false


#################
## Generate Data
#################
f = NonlinearPendulum()  # Get the operators
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=10,              # number of initial conditions
    ti=0.0, tf=20.0,        # initial and final time
    dt=0.001,               # time step
    DS=100,                 # down-sampling
    x0_bnds=(-4.0, 4.0),    # initial condition bounds
    model_type="N",         # model type
    keep_unstable=true,
    filter_tol=4,
)

# Import or generate data depending on the constants
if IMPORTDATA
    global X = readdlm("./scripts/ODE/data/nonlinear_pendulum/X.csv", ',')
    global Xdot = readdlm("./scripts/ODE/data/nonlinear_pendulum/Xdot.csv", ',')
else
    if FIXED_IC
        datasetting.ICs = [[4.0, -4.0], [-4.0, 4.0], [4.0, 4.0], [-4.0, -4.0]]
        for rr in 4.0:0.5:4.5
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
    writedlm("scripts/ODE/data/nonlinear_pendulum/X.csv", X, ",")
    writedlm("scripts/ODE/data/nonlinear_pendulum/Xdot.csv", Xdot, ",")
end

###########################################
## Infer Lyapunov function with NI-LyapInf
###########################################
lyapinf_options = LFI.NILyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    opt_max_iter=10,
)
P2, Q, cost, ∇cost = LFI.nilyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2), Qi=1.0I(2))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)


##############################
## Optimize the level surface
##############################
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * f(x)
cstar, call, x_sample = LFI.sample_maxlevelsurface(
    V2, Vdot2, 1e5, 2, (-4,4); method="memory", history=true,
)

# Print the results
ρstar = sqrt(cstar) * ρmin
println("Optimal max level surface: ", cstar)
println("Non-optimized stability radius from NILyapInf: ", ρmin)
println("Optimal max stability radius from NILyapInf: ", ρstar)


########################################################
## Plot c convergence and SoAs for non-intrusive method
########################################################
fig11 = plot_cstar_convergence(call)
fig12 = plot_doa_results(
    f, cstar, x_sample, P2, Vdot2, (-4,4), (-4,4);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="E3: NILyapInf",
    with_samples=false, dims="N", training_data=X, with_training_data=true,
    integration_params=(f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1, analytical_doa=1
)
display(fig11)
display(fig12)


####################################
## Verify the DoA using Monte Carlo
####################################
ρ_mc, fig13 = verify_doa(
    ρstar,
    (f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type), 
    (-4,4), 5000; M=2, dim=datasetting.N
)
display(fig13)


####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/nonlinear_pendulum/nonintrusive.png", fig12)
    # save("scripts/ODE/plot/nonlinear_pendulum/verify.png", fig13)
end
