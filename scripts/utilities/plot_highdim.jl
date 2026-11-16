"""
Plots of the estimated stability regions of systems with n > 3: planar
cross-sections through the equilibrium with several degrees per panel, and the
radius of the estimate against the radius of the true stability region along
random directions.

Requires `DelimitedFiles`, `benchmark/visualization.jl` (for `draw_truth!` and the legend
entries) and `utilities/lyapinf_highdim.jl` (for `plane_embedding`) to be included first.
"""

const DEGREE_STYLES = Dict(2 => :solid, 4 => :dash, 6 => :dot, 8 => :dashdot)
const DEGREE_LABELS = Dict(2 => "quadratic", 4 => "quartic", 6 => "sextic", 8 => "octic")
const DEGREE_MARKERS = Dict(2 => :circle, 4 => :utriangle, 6 => :rect, 8 => :diamond)
const TRUTH2_COLOR = Makie.categorical_colors(:tol_light, 9)[1]
const QUADRATIC_COLOR = Makie.categorical_colors(:tol_bright, 7)[6]   # purple: the quadratic (SKP) estimate
const QUADRATIC_LABEL = L"Quadratic estimate$$"

"""
    cross_section_panel!(ax, f, estimates, truth, (i, j), n, lims; meshsize, truth2, vdot, skp)

One panel: the reference stability region, streamlines of the vector field
projected on the plane, the boundaries `V = c*` of every estimate, each
drawn with the line style of its degree, with `vdot=true` the zero level set
of V̇ of every estimate in the same line style (orange), optionally the
boundary of a second reference region `truth2` (dash-dotted line), and with
a quadratic (SKP) estimate `skp = (P, cstar)` of the system its ellipse
{q' P q = cstar} (solid purple line, see `draw_ellipse!`).
"""
function cross_section_panel!(ax, f, estimates, truth, (i, j), n, lims; meshsize, truth2=nothing, vdot=false, skp=nothing)
    embed = plane_embedding((i, j), n)
    draw_truth!(ax, truth)
    streamplot!(ax, p -> Point2f(f(embed(p[1], p[2]))[[i, j]]), lims[1] .. lims[2], lims[1] .. lims[2],
                arrow_size=10, colormap=:gray1, alpha=0.4, gridsize=(32, 32, 32))
    xs = range(lims..., step=meshsize)
    for est in estimates
        vdot && contour!(ax, xs, xs, [est.Vdot(embed(a, b)) for a in xs, b in xs], levels=[0.0],
                         color=VDOT_COLOR, linestyle=DEGREE_STYLES[est.order], linewidth=4)
        contour!(ax, xs, xs, [est.V(embed(a, b)) for a in xs, b in xs], levels=[est.cstar],
                 color=:black, linestyle=DEGREE_STYLES[est.order], linewidth=4)
    end
    isnothing(truth2) || draw_truth2!(ax, truth2)
    isnothing(skp) || draw_ellipse!(ax, skp.P[[i, j], [i, j]], skp.cstar)
    limits!(ax, lims..., lims...)
    hidedecorations!(ax, label=false)
end

"Boundary of a second reference region `(xs, ys, mask)` as a dash-dotted line."
function draw_truth2!(ax, (xs, ys, mask))
    contour!(ax, xs, ys, Float64.(mask), levels=[0.5], color=TRUTH2_COLOR, linewidth=3, linestyle=:dashdot)
end
truth2_entry() = LineElement(color=TRUTH2_COLOR, linewidth=3, linestyle=:dashdot)

"""
    draw_ellipse!(ax, B, c; npts)

Boundary of the planar section {p : p' B p = c} of the quadratic (SKP) estimate,
with `B` the 2 × 2 block of its matrix on the plane, drawn exactly from the
parametrization p = √c B^{-1/2} (cos θ, sin θ) (the level sets of the SKP bound
are small, and a contour on the panel mesh would not resolve them) as a solid
purple line.
"""
function draw_ellipse!(ax, B, c; npts=400)
    U = cholesky(Symmetric(Matrix(B))).U            # p' B p = ‖U p‖²
    pts = [Point2f((sqrt(c) .* (U \ [cos(θ), sin(θ)]))...) for θ in range(0, 2π, length=npts)]
    lines!(ax, pts, color=QUADRATIC_COLOR, linewidth=4)
end
quadratic_entry() = LineElement(color=QUADRATIC_COLOR, linewidth=4)

"""
    plot_cross_sections(f, estimates, truths, planes, n; title, lims, labels, panel_size) → Figure

Cross-sections of the estimates on the coordinate planes `planes`, one panel
per plane, with the reference region `truths[k]` of each plane. `labels[k]`
is the LaTeX label of coordinate k.
"""
function plot_cross_sections(f, estimates, truths, planes, n; title, lims, labels, panel_size=420, meshsize=nothing)
    meshsize = isnothing(meshsize) ? (lims[2] - lims[1]) / 200 : meshsize
    with_theme(theme_latexfonts()) do
        m = length(planes)
        fig = Figure(fontsize=35)
        Label(fig[1, 1:m], title, fontsize=42, font=:bold)
        for (k, plane) in enumerate(planes)
            ax = Axis(fig[2, k], xlabel=labels[plane[1]], ylabel=labels[plane[2]],
                      xlabelsize=AXIS_LABEL_SIZE, ylabelsize=AXIS_LABEL_SIZE,
                      width=panel_size, height=panel_size)
            cross_section_panel!(ax, f, estimates, truths[k], plane, n, lims; meshsize=meshsize)
        end
        entries = [LineElement(color=:black, linestyle=DEGREE_STYLES[est.order], linewidth=4) for est in estimates]
        names = [Makie.LaTeXString(DEGREE_LABELS[est.order] * "\$\$") for est in estimates]
        Legend(fig[3, 1:m], [entries..., truth_entry()], [names..., L"true stability region$$"],
               orientation=:horizontal, nbanks=(length(estimates) + 1 > 3 ? 2 : 1), framevisible=false,
               tellheight=true, tellwidth=true, labelsize=40, colgap=40, patchsize=(50, 30))
        resize_to_layout!(fig)
        return fig
    end
end

"""
    plot_directional_radii(rtrue, rest, R; title, xlabel, ylabel) → Figure

Radius of each estimate (`rest[order]`, one entry per direction) against the
radius of the true stability region (`rtrue`) along the same random
directions, on logarithmic axes with the diagonal and the radius `R` of the
domain of interest marked. Points below the diagonal are directions on which
the estimate is conservative.
"""
function plot_directional_radii(rtrue, rest, R; title, xlabel=L"true boundary radius$$", ylabel=L"estimate radius$$",
                                panel_size=520, markersize=11, labelsize=AXIS_LABEL_SIZE)
    with_theme(theme_latexfonts()) do
        fig = Figure(fontsize=35)
        ax = Axis(fig[1, 1], title=title, xlabel=xlabel, ylabel=ylabel, xscale=log10, yscale=log10,
                  xlabelsize=labelsize, ylabelsize=labelsize, width=panel_size, height=panel_size)
        lo = min(minimum(rtrue), minimum(minimum(v) for v in values(rest))) / 1.5
        hi = max(maximum(rtrue), maximum(maximum(v) for v in values(rest))) * 1.5
        lines!(ax, [lo, hi], [lo, hi], color=:gray, linewidth=2)
        vlines!(ax, [R], color=:gray, linestyle=:dash, linewidth=2)
        hlines!(ax, [R], color=:gray, linestyle=:dash, linewidth=2)
        colors = Makie.wong_colors()
        for (k, order) in enumerate(sort(collect(keys(rest))))
            scatter!(ax, rtrue, rest[order], marker=DEGREE_MARKERS[order], color=(colors[k], 0.75),
                     markersize=markersize, strokewidth=0.5, label=DEGREE_LABELS[order])
        end
        limits!(ax, lo, hi, lo, hi)
        axislegend(ax, position=:lt, framevisible=false, labelsize=30)
        resize_to_layout!(fig)
        return fig
    end
end

"""
    plot_estimate_grid(rows, estimates_per_row; title, row_titles, column_titles, lims, labels, transpose) → Figure

Grid of cross-section panels: one row per system (`rows[k]` holds the planar
field `f`, the planar closures of the estimates are built from `embed`, the
reference region `truth`, and optionally a second reference region `truth2`
drawn as a boundary line, and the plane `plane = (i, j)` of the row), one
column per estimate, or the other way round
with `transpose=true`. Each panel shows the estimate `V = c*` (black), the
reference region, the zero level set of V̇ (dashed), the streamlines, as
in the benchmark figures, and for an estimate carrying the quadratic (SKP)
estimate `est.skp = (P, cstar)` of its system the ellipse {q' P q = cstar}
(purple); the SKP estimate is one per system, so the same ellipse is attached to
every estimate of the system.
`labels` is one `(xlabel, ylabel)` pair for the
whole grid, or a vector of pairs with one per system when the systems live
on different planes.
"""
function plot_estimate_grid(rows, estimates_per_row; title=nothing, row_titles, column_titles, lims, labels, panel_size=380,
                            truth2_label=L"second reference$$", transpose=false, quadratic_label=QUADRATIC_LABEL)
    with_theme(theme_latexfonts()) do
        nest, nsys = maximum(length, estimates_per_row), length(rows)
        nrow, ncol = transpose ? (nest, nsys) : (nsys, nest)
        fig = Figure(fontsize=35)
        isnothing(title) || Label(fig[1, 1:ncol], title, fontsize=42, font=:bold)
        for (k, row) in enumerate(rows)
            lab = labels isa AbstractVector ? labels[k] : labels
            for (l, est) in enumerate(estimates_per_row[k])
                i, j = transpose ? (l, k) : (k, l)   # grid row and column of the panel
                ax = Axis(fig[i+1, j], title=i == 1 ? (transpose ? row_titles[k] : column_titles[l]) : "",
                          xlabel=(i == nrow || labels isa AbstractVector) ? lab[1] : "", ylabel=j == 1 ? lab[2] : "",
                          xlabelsize=AXIS_LABEL_SIZE, ylabelsize=AXIS_LABEL_SIZE,
                          width=panel_size, height=panel_size)
                doa_panel!(ax, row.f, p -> est.V(row.embed(p...)), p -> est.Vdot(row.embed(p...)), est.cstar,
                           row.truth, lims, lims; meshsize=(lims[2] - lims[1]) / 200)
                haskey(row, :truth2) && draw_truth2!(ax, row.truth2)
                haskey(est, :skp) && draw_ellipse!(ax, est.skp.P[[row.plane...], [row.plane...]], est.skp.cstar)
                j == 1 && Label(fig[i+1, 0], transpose ? column_titles[l] : row_titles[k],
                                rotation=π / 2, fontsize=38, font=:bold, tellheight=false)
            end
        end
        has2 = any(row -> haskey(row, :truth2), rows)
        entries = [estimate_entry(), truth_entry(), vdot_line_entry()]
        names = [L"estimated stability region$$", L"true stability region$$", L"\frac{d\tilde{V}}{dt}=0"]
        if has2
            push!(entries, truth2_entry())
            push!(names, truth2_label)
        end
        if any(est -> haskey(est, :skp), Iterators.flatten(estimates_per_row))
            push!(entries, quadratic_entry())
            push!(names, quadratic_label)
        end
        Legend(fig[nrow+2, 1:ncol], entries, names,
               orientation=:horizontal, nbanks=2, framevisible=false, tellheight=true, tellwidth=false,
               labelsize=32, colgap=30, patchsize=(50, 30))
        trim!(fig.layout)
        resize_to_layout!(fig)
        return fig
    end
end

"""
    plot_plane_grid(f, estimates, truths, planes, n; title, lims, labels, ncols, truths2, vdot, skp) → Figure

Cross-sections of the estimates of one system on the coordinate planes
`planes`, `ncols` panels per row, every estimate on every panel with the line
style of its degree, the reference region `truths[k]` of plane k, optionally
the boundary of a second reference region `truths2[k]`, with `vdot=true`
the zero level set of V̇ of every estimate, and with a quadratic (SKP)
estimate `skp = (P, cstar)` of the system its ellipse on every plane (solid
purple line, `quadratic_label`). `labels[i]` is the LaTeX label of
coordinate i.
"""
function plot_plane_grid(f, estimates, truths, planes, n; title, lims, labels, ncols, truths2=nothing, vdot=false,
                         truth2_label=L"second reference$$", skp=nothing, quadratic_label=QUADRATIC_LABEL,
                         panel_size=300, labelsize=AXIS_LABEL_SIZE, meshsize=nothing)
    meshsize = isnothing(meshsize) ? (lims[2] - lims[1]) / 200 : meshsize
    with_theme(theme_latexfonts()) do
        nrows = cld(length(planes), ncols)
        fig = Figure(fontsize=35)
        Label(fig[1, 1:ncols], title, fontsize=42, font=:bold)
        for (k, plane) in enumerate(planes)
            row, col = fldmod1(k, ncols)
            ax = Axis(fig[row+1, col], xlabel=labels[plane[1]], ylabel=labels[plane[2]],
                      xlabelsize=labelsize, ylabelsize=labelsize, width=panel_size, height=panel_size)
            cross_section_panel!(ax, f, estimates, truths[k], plane, n, lims; meshsize, vdot, skp,
                                 truth2=isnothing(truths2) ? nothing : truths2[k])
        end
        entries = Any[LineElement(color=:black, linestyle=DEGREE_STYLES[est.order], linewidth=4) for est in estimates]
        names = Any[Makie.LaTeXString(DEGREE_LABELS[est.order] * "\$\$") for est in estimates]
        push!(entries, truth_entry()); push!(names, L"true stability region$$")
        if !isnothing(truths2)
            push!(entries, truth2_entry()); push!(names, truth2_label)
        end
        if vdot
            for est in estimates
                push!(entries, LineElement(color=VDOT_COLOR, linestyle=DEGREE_STYLES[est.order], linewidth=4))
                push!(names, L"\frac{d\tilde{V}}{dt}=0\ \text{(%$(DEGREE_LABELS[est.order]))}")
            end
        end
        if !isnothing(skp)
            push!(entries, quadratic_entry()); push!(names, quadratic_label)
        end
        # Spanning elements do not widen the figure: no more legend columns than panel columns, two under narrow rows
        nbanks = max(1, cld(length(entries), min(ncols, ncols <= 3 ? 2 : ncols)))
        Legend(fig[nrows+2, 1:ncols], entries, names, orientation=:horizontal, nbanks=nbanks, framevisible=false,
               tellheight=true, tellwidth=false, labelsize=36, colgap=30, patchsize=(50, 30))
        resize_to_layout!(fig)
        return fig
    end
end

## Saved data

const DEGREE_TITLES = Dict(2 => "Quadratic", 4 => "Quartic", 6 => "Sextic", 8 => "Octic")

"""
    read_columns(path) → Dict

Columns of a CSV file with a header line, by column name.
"""
function read_columns(path)
    M, header = readdlm(path, ','; header=true)
    return Dict(String(h) => M[:, k] for (k, h) in enumerate(vec(header)))
end

"""
    read_settings(path) → Dict

Key-value pairs of a two-column CSV file of settings.
"""
read_settings(path) = Dict(String(row[1]) => row[2] for row in eachrow(readdlm(path, ',')))
