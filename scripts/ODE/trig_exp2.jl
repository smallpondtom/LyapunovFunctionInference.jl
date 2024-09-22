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
        datasetting.ICs, datasetting.num_ic = square_ic(3.0, datasetting.num_ic, 
                                                        length_range=(1.0, 3.0), length_step=1.0)
    end
    global X, Xdot = generate_data(datasetting, f)  # Generate the data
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
P2, Q, cost, ∇cost = LFI.nilyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2), Qi=0.065I(2))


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

# Print the results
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
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Trig-Exp Nonlinear",
    with_samples=false, dims="N", with_training_data=false, training_data=X,
    integration_params=(f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.05, analytical_doa=1,
    with_Vdot_area=false, with_ball=false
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
    # save("scripts/ODE/plot/trig_exp2/data.png", fig0)
    save("scripts/ODE/plot/trig_exp2/nonintrusive.png", fig12)
    # save("scripts/ODE/plot/trig_exp2/verify.png", fig13)
end

