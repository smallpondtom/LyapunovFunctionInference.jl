"""
Two machine power system model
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
IMPORTDATA = false  # To reproduce the results in paper, set this to true
# SAVEDATA = IMPORTDATA ? false : true
FIXED_IC = true
SAVEDATA = false


########
## Main
########
f = TwoMachinePowerSystem()  # Get the operators
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=5,              # number of initial conditions
    ti=0.0, tf=10.0,        # initial and final time
    dt=0.01,               # time step
    DS=1,                 # down-sampling
    x0_bnds=(-3.0, 3.0),    # initial condition bounds
    model_type="N"          # model type
)
if IMPORTDATA
    global X = readdlm("scripts/ODE/data/two_machine_power_sys/X.csv", ',')
    global Xdot = readdlm("scripts/ODE/data/two_machine_power_sys/Xdot.csv", ',')
# else
#     while true
#         global X, Xdot = try
#             generate_data(datasetting, f)  # Generate the data
#         catch 
#             continue
#         end
#         break
#     end
# end
else
    if FIXED_IC
        θ = range(0, stop=2π*(1-1/datasetting.num_ic), length=datasetting.num_ic)
        datasetting.ICs = [0.5 * [cos(θ[i]), sin(θ[i])] for i in 1:datasetting.num_ic]
        global X, Xdot = generate_data(datasetting, f)  # Generate the data
    else
        global X, Xdot = generate_data(datasetting, f)  # Generate the data
    end
end

## Save the data
if SAVEDATA
    writedlm("scripts/ODE/data/two_machine_power_sys/X.csv", X, ",")
    writedlm("scripts/ODE/data/two_machine_power_sys/Xdot.csv", Xdot, ",")
end


## Plot the data
fig1 = Figure()
ax = Axis(fig1[1, 1])
tspan = (datasetting.ti:datasetting.dt:datasetting.tf)[1:datasetting.DS:end]
lines!(ax, tspan, X[1,1:length(tspan)], color=:blue, linewidth=5)
lines!(ax, tspan, X[2,1:length(tspan)], color=:red, linewidth=5)
hidedecorations!(ax)
hidespines!(ax, :t, :r)
display(fig1)
# save("scripts/ODE/plot/two_machine_power_sys/data.pdf", fig1)

# Phase portrait
fig1 = Figure()
ax = Axis(fig1[1, 1])
lines!(ax, X[1,1:length(tspan)], X[2,1:length(tspan)], linewidth=5)
hidedecorations!(ax)
hidespines!(ax, :t, :r)
display(fig1)
# save("scripts/ODE/plot/two_machine_power_sys/phase_portrait.pdf", fig1)


## Compute the Lyapunov function using Non-Intrusive LyapInf
lyapinf_options = LFI.NonInt_LyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
)
P2, Q, cost, ∇cost = LFI.NonInt_LyapInf(X, Xdot, lyapinf_options; Pi=1.0I(2))


## Compute the DoAs
ρ_min, ρ_max = LFI.DoA(P2)

## Sample the maximum level c
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * f(x)
c_star2, c_all, x_sample = LFI.doa_sampling(
    V2,
    Vdot2,
    1e6, 2, (-3,3);
    method="memory", history=true, n_strata=8, uniform_state_space=true
)

## Print the results
ρ_star2 = sqrt(c_star2) * ρ_min
println("c_star1 = ", c_star2)
println("ρ_min = ", ρ_min)
println("ρ_star = ", ρ_star2)

## Plot c convergence and DoAs for non-intrusive method
fig11 = plot_cstar_convergence(c_all)
fig12 = plot_doa_results(
    f, c_star2, x_sample, P2[1:2,1:2], Vdot2, (-3,3), (-3,3);
    heatmap_lb=-3, meshsize=1e-2, ax2title="NI-LyapInf",
    with_samples=false, dims="N",
    with_training_data=true, training_data=X
)
display(fig11)
display(fig12)


## Verify the DoA using Monte Carlo
ρ_mc, fig13 = verify_doa(
    ρ_star2,
    (f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type), 
    (-3,3), 5000; M=1.05, dim=datasetting.N
)
display(fig13)



## Save the figures
if SAVEFIG
    save("scripts/ODE/plot/two_machine_power_sys/nonintrusive.png", fig12)
    save("scripts/ODE/plot/two_machine_power_sys/verify.png", fig13)
end

