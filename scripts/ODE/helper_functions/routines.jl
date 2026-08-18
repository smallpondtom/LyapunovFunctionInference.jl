# Shared routines for the ODE experiment scripts.
# Load after models.jl, integrate_models.jl, and visualization.jl, and after
# `const LFI = LyapunovFunctionInference` is defined.

"""
    model_dynamics(ops, model_type) → f

Return the black-box dynamics function `f(x) = ẋ` for the polynomial operators
`ops` and `model_type` ("Q", "C", or "QC"). If a function is passed instead of
operators, it is returned unchanged.
"""
function model_dynamics(ops::Operators, model_type::String)
    if model_type == "Q"
        return (x) -> ops.A * x + ops.A2u * (x ⊘ x)
    elseif model_type == "C"
        return (x) -> ops.A * x + ops.A3u * ⊘(x, 3)
    elseif model_type == "QC"
        return (x) -> ops.A * x + ops.A2u * (x ⊘ x) + ops.A3u * ⊘(x, 3)
    else
        error("Invalid model type: $(model_type)")
    end
end
model_dynamics(f::Function, ::String) = f


"""
    infer_lyapunov(X, Xdot; Pi=nothing, Qi=nothing, kwargs...) → P, Q, cost, ∇cost

Infer a Lyapunov function from trajectory data with LyapInf. Keyword arguments
are forwarded to `LFI.LyapInfOptions` (defaults: SCS optimizer, optimize P
only, verbose).
"""
function infer_lyapunov(X, Xdot; Pi=nothing, Qi=nothing, kwargs...)
    options = LFI.LyapInfOptions(;
        optimizer="SCS",
        optimize_PandQ="P",
        verbose=true,
        kwargs...
    )
    return LFI.lyapinf(X, Xdot, options; Pi=Pi, Qi=Qi)
end


"""
    quadratic_lyapunov_functions(P, f) → V, Vdot

Callable quadratic Lyapunov function `V(x) = x'Px` and its time derivative
`V̇(x) = 2x'P f(x)` for the dynamics `f`.
"""
function quadratic_lyapunov_functions(P, f::Function)
    V = (x) -> x' * P * x
    Vdot = (x) -> 2.0 * (x' * P * f(x))
    return V, Vdot
end


"""
    estimate_doa(V, Vdot, N, bounds; ns=1e5, P=nothing) → NamedTuple

Estimate the maximal level value c* of the Lyapunov function by Monte Carlo
sampling (memory method) and, if the quadratic matrix `P` is provided, the
associated stability radii. Returns a named tuple with fields
`cstar, call, x_sample, ρmin, ρmax, ρstar`.
"""
function estimate_doa(V, Vdot, N::Int, bounds; ns=1e5, P=nothing)
    cstar, call, x_sample = LFI.sample_maxlevelsurface(
        V, Vdot, ns, N, bounds; method="memory", history=true
    )
    if isnothing(P)
        return (cstar=cstar, call=call, x_sample=x_sample, ρmin=nothing, ρmax=nothing, ρstar=nothing)
    end
    ρmin, ρmax = LFI.minmax_ellipsoid_radius(P)
    ρstar = sqrt(cstar) * ρmin
    return (cstar=cstar, call=call, x_sample=x_sample, ρmin=ρmin, ρmax=ρmax, ρstar=ρstar)
end


"""
    print_doa_summary(doa; ρskp=nothing)

Print the estimated level surface and stability radii returned by
[`estimate_doa`](@ref).
"""
function print_doa_summary(doa; ρskp=nothing)
    println("Optimal max level surface: ", doa.cstar)
    isnothing(ρskp) || println("SKP stability radius: ", ρskp)
    isnothing(doa.ρmin) || println("Non-optimized stability radius from NI-LyapInf: ", doa.ρmin)
    isnothing(doa.ρstar) || println("Optimal max stability radius from NI-LyapInf: ", doa.ρstar)
    return nothing
end


"""
    plot_training_trajectories(X, datasetting) → fig

Plot the states of the first training trajectory over time (sanity check).
"""
function plot_training_trajectories(X, datasetting)
    fig = Figure()
    ax = Axis(fig[1, 1])
    tspan = (datasetting.ti:datasetting.dt:datasetting.tf)[1:datasetting.DS:end]
    nt = min(length(tspan), size(X, 2))
    for i in 1:size(X, 1)
        lines!(ax, tspan[1:nt], X[i, 1:nt], linewidth=2)
    end
    hidedecorations!(ax)
    hidespines!(ax, :t, :r)
    return fig
end


"""
    plot_training_phase_portrait(X, datasetting; pairs=[(1, 2)]) → fig

Plot the first training trajectory in phase space for each state pair.
"""
function plot_training_phase_portrait(X, datasetting; pairs=[(1, 2)])
    fig = Figure()
    ax = Axis(fig[1, 1])
    tspan = (datasetting.ti:datasetting.dt:datasetting.tf)[1:datasetting.DS:end]
    nt = min(length(tspan), size(X, 2))
    for (i, j) in pairs
        lines!(ax, X[i, 1:nt], X[j, 1:nt], linewidth=2)
    end
    hidedecorations!(ax)
    hidespines!(ax, :t, :r)
    return fig
end


"""
    save_figures(plotdir, figs::Pair...)

Save each `"filename.png" => fig` pair into `plotdir` (created if missing).
"""
function save_figures(plotdir::AbstractString, figs::Pair...)
    mkpath(plotdir)
    for (name, fig) in figs
        path = joinpath(plotdir, name)
        save(path, fig)
        @info "Saved $(path)"
    end
    return nothing
end
