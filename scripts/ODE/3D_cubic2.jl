"""
A stable 3D model with analytical DoA
"""

##############
## Packages
##############
using DelimitedFiles: writedlm, readdlm
using GLMakie 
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


############
## CONSTANTS
############
SAMPLE = true
SAVEFIG = true
IMPORTDATA = false  # To reproduce the results in paper, set this to true
SAVEDATA = false    # To reproduce the results in paper, set this to false
FIXED_IC = true



#################
## Generate Data
#################
ops = Stable3D2()  # Get the operators

# Define the data settings
datasetting = DataSetting(
    N=3,                    # dimension
    num_ic=10,              # number of initial conditions
    ti=0.0, tf=5.0,         # initial and final time
    dt=0.01,                # time step
    DS=1,                   # down-sampling
    x0_bnds=(-1.0, 1.0),    # initial condition bounds
    model_type="C",         # model type
    keep_unstable=true,
    filter_tol=2,
)

# Import or generate the data depending on the constantsj
if IMPORTDATA
    global X = readdlm("scripts/ODE/data/3D_cubic2/X.csv", ',')
    global Xdot = readdlm("scripts/ODE/data/3D_cubic2/Xdot.csv", ',')
else
    if FIXED_IC
        ϕ = range(0, stop=π, length=datasetting.num_ic)
        θ = range(0, stop=2π*(1-1/datasetting.num_ic), length=datasetting.num_ic)
        angles = vec(collect(Iterators.product(ϕ, θ)))
        datasetting.ICs = [1.0 * [sin(ϕ)*cos(θ), sin(ϕ)*sin(θ), cos(ϕ)] for (ϕ, θ) in angles]
        datasetting.num_ic = length(datasetting.ICs)
        global X, Xdot = generate_data(datasetting, ops)  # Generate the data
    else
        global X, Xdot = generate_data(datasetting, ops)  # Generate the data
    end
end

## Save the data
if SAVEDATA
    writedlm("scripts/ODE/data/3D_cubic2/X.csv", X, ",")
    writedlm("scripts/ODE/data/3D_cubic2/Xdot.csv", Xdot, ",")
end


###############################
## Infer the Lyapunov function
###############################
# Compute the Lyapunov function using Intrusive LyapInf
lyapinf_options = LFI.LyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    is_quad=false,
    is_cubic=true,
)
P1, Q, cost, ∇cost = LFI.lyapinf(ops, X, lyapinf_options; Pi=1.0I(3), Qi=0.1I(3))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P1)
ρskp, _ = LFI.skp_levelsurface(P1, ops.A, G=ops.G, dims=(1,3))


##############################
## Optimize the level surface
##############################
cstar1, call, x_sample = nothing, nothing, nothing
V1(x) = x' * P1 * x
Vdot1(x) = 2*x' * P1 * ops.A * x  + 2*x' * P1 * ops.E * ⊘(x,x,x)
if SAMPLE
    cstar1, call, x_sample = LFI.sample_maxlevelsurface(
        V1, Vdot1, 1e5, 3, (-3.0,3.0); method="memory", history=true
    )
else
    cstar1 = LFI.opt_maxlevelsurface(ops, P1, (1,3); verbose=true)
end

# Print the results
ρstar1 = sqrt(cstar1) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar1)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from LyapInf: ", ρmin)
println("Optimal max stability radius from LyapInf: ", ρstar1)


###########################################################
## Plot level surface convergence and SoA intrusive method
###########################################################
if SAMPLE
    fig31 = plot_cstar_convergence(call)
    display(GLMakie.Screen(), fig31)
end
fig32 = plot_doa_results_3D(
    ops, cstar1, x_sample, P1, Vdot1, (-1.5,1.5), (-1.5,1.5), (-1.5,1.5);
    meshsize=3e-2, ax2title="Intrusive LyapInf: DoA", dims="C",
    with_streamplot=false, with_samples=false, animate=false,
    with_training_data=true, training_data=X, with_Vdot_area=false
)
display(GLMakie.Screen(), fig32)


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
)
P2, Q, cost, ∇cost = LFI.nilyapinf(X, Xdot, lyapinf_options; Qi=0.1I(3))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)
ρskp, _ = LFI.skp_levelsurface(P2, ops.A, H=ops.H, G=ops.G, dims=(1,2,3))


##############################
## Optimize the level surface
##############################
cstar2, call, x_sample = nothing, nothing, nothing
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * ops.A * x + 2*x' * P2 * ops.F * (x ⊘ x) + 2*x' * P2 * ops.E * ⊘(x,x,x)
if SAMPLE
    cstar2, call, x_sample = LFI.sample_maxlevelsurface(
        V2, Vdot2, 1e5, 3, (-3.0,3.0); method="memory", history=true
    )
else 
    cstar2 = LFI.opt_maxlevelsurface(ops, P2, (1,2,3); verbose=true)
end

# Print the results
ρstar2 = sqrt(cstar2) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar2)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from NI-LyapInf: ", ρmin)
println("Optimal max stability radius from NI-LyapInf: ", ρstar2)


####################################################################
## Plot level surface convergence and SoAs for non-intrusive method
####################################################################
if SAMPLE
    fig33 = plot_cstar_convergence(c_all)
    display(GLMakie.Screen(), fig33)
end
fig34 = plot_doa_results_3D(
    ops, c_star2, x_sample, P2, Vdot2, (-3.0,3.0), (-3.0,3.0), (-3.0,3.0);
    meshsize=3.0e-2, ax2title="Non-Intrusive LyapInf: DoA", dims="QC",
    with_streamplot=false, with_samples=false, animate=false,
    with_training_data=true, training_data=X
)
display(GLMakie.Screen(), fig34)


###############################################
## Plot the comparison of LyapInf & NI-LyapInf
###############################################
fig35 = plot_doa_comparison_results_3d(ρstar1, ρstar2, ρskp, (-3.0,3.0))
display(GLMakie.Screen(), fig35)


###############################################
## Verify the SoA using Monte Carlo simulation
###############################################
ρ_mc, fig35 = verify_doa_3D(
    ρstar1, ρstar2, ρskp,
    ([ops.A, ops.F, ops.E], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    (-3.0,3.0), 12000; M=1.0, dim=datasetting.N, animate=false, show_samples_3d=true, 
    every_k_loop_sample_2d=2
)
display(GLMakie.Screen(), fig35)


#######################################################
## Plot both LyapInf and NI-LyapInf on the same figure
#######################################################
fig36 = plot_both_doa_results_3D(
    ops, cstar1, cstar2, P1, P2, Vdot1, Vdot2, (-3,3), (-3,3), (-3,3); 
    meshsize=1e-2, dims="QC", with_streamplot=false,
    with_training_data=true, training_data=X
)
display(GLMakie.Screen(), fig36)


####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/3D_cubic2/intrusive.png", fig32)
    save("scripts/ODE/plot/3D_cubic2/nonintrusive.png", fig33)
    save("scripts/ODE/plot/3D_cubic2/comparison.png", fig34)
    save("scripts/ODE/plot/3D_cubic2/verify.png", fig35)
    save("scripts/ODE/plot/3D_cubic2/intrusive_and_nonintrusive.png", fig36)
end
