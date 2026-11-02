"""
Figures of the benchmark examples from the saved results in data/<name>/, so
they can be redrawn without rerunning LyapInf. Each example script includes
this file and calls `plot_example(name)` at its end; run on its own, it redraws
every example whose results exist (or those named on the command line):

    julia --project=scripts scripts/benchmark/plot_benchmarks.jl [name …]
"""

## Packages
using CairoMakie
using DelimitedFiles
using LinearAlgebra
using LyapunovFunctionInference
const LFI = LyapunovFunctionInference

## Helper functions
isdefined(Main, :quad2d) || include("models.jl")
isdefined(Main, :rk4) || include("integrator.jl")
isdefined(Main, :doa_panel!) || include("visualization.jl")

const BENCHMARK_DATADIR = joinpath(@__DIR__, "data")
const BENCHMARK_PLOTDIR = joinpath(@__DIR__, "plots")
const DEGREE_LABELS = Dict(2 => "Quadratic", 4 => "Quartic", 6 => "Sextic", 8 => "Octic")

"Saved settings of an example as a Dict of numbers (or strings)."
function read_settings(name)
    raw = readdlm(joinpath(BENCHMARK_DATADIR, name, "settings.csv"), ',')
    return Dict(String(k) => v for (k, v) in eachrow(raw))
end

"""
    load_estimates(name, f, n, R) → Vector of named tuples

The selected estimate of every saved degree, with `V`, `Vdot` in original
coordinates rebuilt from the Gram matrix, as `plot_doa_2d` expects.
"""
function load_estimates(name, f, n, R)
    dir = joinpath(BENCHMARK_DATADIR, name)
    table, header = readdlm(joinpath(dir, "summary.csv"), ','; header=true)
    col(row, key) = row[findfirst(==(key), vec(header))]
    fR = x -> f(R .* x) ./ R
    return map(eachrow(table)) do row
        d = Int(col(row, "degree"))
        P = readdlm(joinpath(dir, "gram_degree$(d).csv"), ',')
        V, Vdot = LFI.sos_lyapunov_functions(P, n; f=fR)
        (degree=d, γ=col(row, "gamma"), cstar=col(row, "cstar"), P=P,
         V=x -> V(x ./ R), Vdot=x -> Vdot(x ./ R))
    end
end

"Saved reference regions: a closed boundary (Point2f) or a list of grid masks."
function load_truths(name)
    dir = joinpath(BENCHMARK_DATADIR, name)
    boundary = joinpath(dir, "truth_boundary.csv")
    if isfile(boundary)
        B = readdlm(boundary, ',')
        return [Point2f(B[i, 1], B[i, 2]) for i in axes(B, 1)]
    end
    xs = vec(readdlm(joinpath(dir, "truth_grid.csv"), ','))
    k = 1
    truths = []
    while isfile(joinpath(dir, "truth_$(k).csv"))
        push!(truths, (xs, xs, Bool.(readdlm(joinpath(dir, "truth_$(k).csv"), ','))))
        k += 1
    end
    return truths
end

## Example specifications: model (from the saved settings), dimension, title, plotting window
const EXAMPLES = Dict(
    "quad2d" => (model=s -> quad2d(), n=2, title="2D Quadratic"),
    "nonlin_pend" => (model=s -> nonlinear_pendulum(), n=2, title="Nonlinear Pendulum"),
    "lotka_volterra" => (model=s -> lotka_volterra(), n=2, title="Lotka–Volterra"),
    "sat_pend" => (model=s -> saturated_pendulum(b=s["b"], k=(s["k1"], s["k2"]), umax=s["umax"]), n=2,
                   title="Saturated Inverted Pendulum"),
    "cubic3d" => (model=s -> cubic3d(), n=3, title="3D Cubic"),
    "vanderpol" => (model=s -> vanderpol(s["mu"]), n=2, title="Van der Pol Oscillator"),
    "twomachine" => (model=s -> twomachine(s["delta"]), n=2, title="Two-Machine Power System"),
)

"""
    plot_example(name)

Redraw the figure(s) of one example from data/<name>/ into plots/.
"""
function plot_example(name)
    spec = EXAMPLES[name]
    s = read_settings(name)
    f = spec.model(s)
    R = s["R"]
    lims = haskey(s, "plot_lim") ? (-s["plot_lim"], s["plot_lim"]) : (-R, R)
    estimates = load_estimates(name, f, spec.n, R)
    truths = load_truths(name)
    mkpath(BENCHMARK_PLOTDIR)

    if spec.n == 3
        CairoMakie.activate!()
        fig = plot_doa_crosssections(f, only(estimates), truths; title=spec.title, lims=lims)
        save(joinpath(BENCHMARK_PLOTDIR, "$(name)_crosssections.png"), fig; px_per_unit=3)
        # The 3D views need GLMakie (volume rendering); it is loaded only here.
        @eval Main using GLMakie
        Base.invokelatest() do
            Main.GLMakie.activate!()
            est = only(estimates)
            fig3 = plot_doa_3d(est, est.P ./ R^2; title=spec.title, lims=lims)  # V = x'(P/R²)x in original coordinates
            save(joinpath(BENCHMARK_PLOTDIR, "$(name)_3d.png"), fig3; px_per_unit=6)
            CairoMakie.activate!()
        end
    else
        truth = truths isa AbstractVector{<:Point2} ? truths : only(truths)
        panel_titles = length(estimates) > 1 ? [DEGREE_LABELS[e.degree] for e in estimates] : nothing
        fig = plot_doa_2d(f, estimates, truth; title=spec.title, panel_titles=panel_titles, xlims=lims)
        save(joinpath(BENCHMARK_PLOTDIR, "$(name).png"), fig; px_per_unit=3)
    end
    @info "Plotted $(name)"
end

if abspath(PROGRAM_FILE) == @__FILE__
    names = isempty(ARGS) ? filter(n -> isdir(joinpath(BENCHMARK_DATADIR, n)), sort(collect(keys(EXAMPLES)))) : ARGS
    foreach(plot_example, names)
end
