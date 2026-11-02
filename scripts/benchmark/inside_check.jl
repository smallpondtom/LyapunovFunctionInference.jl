"""
Does every saved estimate {V ≤ c*} lie inside the reference stability region?
For each example and degree, counts the grid nodes of the reference (the
plane grids, or a fine grid inside the Van der Pol limit cycle) that lie in
the estimate but not in the reference region. Redirect the output to
data/inside_check.log.

Run from the repository root, after the example scripts:
    julia --project=scripts scripts/benchmark/inside_check.jl
"""

## Packages
using CairoMakie
using DelimitedFiles
using LinearAlgebra
using LyapunovFunctionInference
using Printf
const LFI = LyapunovFunctionInference

## Helper functions
include("models.jl")
include("integrator.jl")
include("plot_benchmarks.jl")

"Point-in-polygon test by the winding number, robust to a boundary traced more than once."
function inside_polygon(p, poly)
    w = 0
    j = length(poly)
    for i in eachindex(poly)
        a, b = poly[j], poly[i]
        cross = (b[1] - a[1]) * (p[2] - a[2]) - (p[1] - a[1]) * (b[2] - a[2])
        if a[2] <= p[2]
            b[2] > p[2] && cross > 0 && (w += 1)
        else
            b[2] <= p[2] && cross < 0 && (w -= 1)
        end
        j = i
    end
    return w != 0
end

planes3 = [(1, 2), (1, 3), (2, 3)]
for name in sort(collect(keys(EXAMPLES)))
    isdir(joinpath(BENCHMARK_DATADIR, name)) || continue
    spec = EXAMPLES[name]
    s = read_settings(name)
    f = spec.model(s)
    estimates = load_estimates(name, f, spec.n, s["R"])
    truths = load_truths(name)
    for e in estimates
        if truths isa AbstractVector{<:Point2}
            g = range(-s["R"], s["R"], step=0.01)
            nodes = [[a, b] for a in g, b in g]
            est = [e.V(x) <= e.cstar for x in nodes]
            out = count(est .& .![inside_polygon(Point2f(x...), truths) for x in nodes])
            @printf "%-15s degree %d: %6d nodes in the estimate, %d outside the true region\n" name e.degree count(est) out
        else
            for (k, (xs, ys, mask)) in enumerate(truths)
                embed = spec.n == 3 ? ((a, b) -> (x = zeros(3); x[planes3[k][1]] = a; x[planes3[k][2]] = b; x)) : ((a, b) -> [a, b])
                est = [e.V(embed(a, b)) <= e.cstar for a in xs, b in ys]
                @printf "%-15s degree %d plane %d: %6d nodes in the estimate, %d outside the true region\n" name e.degree k count(est) count(est .& .!mask)
            end
        end
    end
end
