"""
Plots of the estimated stability regions {V ≤ c*} against the true ones.
"""

const TRUE_COLOR = Makie.categorical_colors(:tol_light, 9)[5]
const VDOT_COLOR = Makie.resample_cmap(:Wistia, 10)[end]
const AXIS_LABEL_SIZE = 50

# The true stability region: a polygon (analytical boundary) or a grid mask
draw_truth!(ax, boundary::AbstractVector{<:Point2}) = poly!(ax, boundary, color=(TRUE_COLOR, 0.7))

function draw_truth!(ax, (xs, ys, mask)::Tuple)
    heatmap!(ax, xs, ys, map(m -> m ? 1.0 : NaN, mask),
             colormap=[(TRUE_COLOR, 0.7), (TRUE_COLOR, 0.7)], nan_color=:transparent)
end

"""
    doa_panel!(ax, field, V, Vdot, cstar, truth, xlims, ylims; meshsize)

One panel: the true stability region, streamlines of the planar vector field
`field`, the zero level set of `Vdot` (dashed), and the estimate `V = c*`.
"""
function doa_panel!(ax, field, V, Vdot, cstar, truth, xlims, ylims; meshsize=1e-2)
    draw_truth!(ax, truth)
    streamplot!(ax, x -> Point2f(field(x)), xlims[1] .. xlims[2], ylims[1] .. ylims[2],
                arrow_size=10, colormap=:gray1, alpha=0.4, gridsize=(32, 32, 32))

    xs, ys = range(xlims..., step=meshsize), range(ylims..., step=meshsize)
    contour!(ax, xs, ys, [Vdot([x, y]) for x in xs, y in ys], levels=[0.0],
             color=VDOT_COLOR, linestyle=:dash, linewidth=4)
    contour!(ax, xs, ys, [V([x, y]) for x in xs, y in ys], levels=[cstar],
             color=:black, linewidth=4)

    limits!(ax, xlims..., ylims...)
    hidedecorations!(ax, label=false)
end

estimate_entry() = LineElement(color=:black, linewidth=4)
truth_entry() = PolyElement(color=(TRUE_COLOR, 0.7), strokecolor=:transparent)
vdot_line_entry() = LineElement(color=VDOT_COLOR, linestyle=:dash, linewidth=4)

"""
    plot_doa_2d(f, estimates, truth; title, panel_titles, xlims, ylims) → Figure

Estimated stability regions of a 2D system, one panel per estimate (a named
tuple with `V`, `Vdot`, `cstar`). A single estimate gets `title` as its axis
title; several get `panel_titles` under the figure title `title`.
"""
function plot_doa_2d(f, estimates, truth; title, panel_titles=nothing, xlims, ylims=xlims,
                     panel_size=420)
    with_theme(theme_latexfonts()) do
        n = length(estimates)
        fig = Figure(fontsize=35)
        row = 1
        if n > 1
            Label(fig[row, 1:n], title, fontsize=42, font=:bold)
            row += 1
        end

        for (i, est) in enumerate(estimates)
            ax = Axis(fig[row, i], title=n > 1 ? panel_titles[i] : title,
                      xlabel=L"x_1", ylabel=i == 1 ? L"x_2" : "",
                      xlabelsize=AXIS_LABEL_SIZE, ylabelsize=AXIS_LABEL_SIZE,
                      width=panel_size, height=panel_size)
            doa_panel!(ax, f, est.V, est.Vdot, est.cstar, truth, xlims, ylims)
        end

        Legend(fig[row+1, 1:n],
               [estimate_entry(), truth_entry(), vdot_line_entry()],
               [L"estimated stability region$$", L"true stability region$$", L"\frac{d\tilde{V}}{dt}=0"],
               orientation=n > 1 ? :horizontal : :vertical, framevisible=false,
               tellheight=true, tellwidth=true, labelsize=40, colgap=40, patchsize=(50, 30))
        resize_to_layout!(fig)
        return fig
    end
end

"""
    plot_doa_crosssections(f, est, truths; title, lims) → Figure

Estimated stability region of a 3D system on the coordinate planes x₃ = 0,
x₂ = 0, x₁ = 0 (stacked vertically), each against the true stability region
`truths[k]` of that plane.
"""
function plot_doa_crosssections(f, est, truths; title, lims, panel_size=420)
    planes = [(1, 2), (1, 3), (2, 3)]
    function embed((i, j), a, b)
        x = zeros(3)
        x[i], x[j] = a, b
        return x
    end

    with_theme(theme_latexfonts()) do
        fig = Figure(fontsize=35)
        Label(fig[1, 1], title, fontsize=42, font=:bold)
        for (k, (i, j)) in enumerate(planes)
            ax = Axis(fig[k+1, 1], xlabel=L"x_{%$i}", ylabel=L"x_{%$j}",
                      xlabelsize=AXIS_LABEL_SIZE, ylabelsize=AXIS_LABEL_SIZE,
                      width=panel_size, height=panel_size)
            doa_panel!(ax,
                p -> f(embed((i, j), p...))[[i, j]],
                p -> est.V(embed((i, j), p...)),
                p -> est.Vdot(embed((i, j), p...)),
                est.cstar, truths[k], lims, lims)
        end
        Legend(fig[5, 1],
               [estimate_entry(), truth_entry(), vdot_line_entry()],
               [L"estimated stability region$$", L"true stability region$$", L"\frac{d\tilde{V}}{dt}=0"],
               framevisible=false, tellheight=true, tellwidth=true,
               labelsize=40, patchsize=(50, 30))
        resize_to_layout!(fig)
        return fig
    end
end

# Wireframe of the ellipsoid {x : x'Mx = c}
function ellipsoid_wireframe!(ax, M, c; n=20)
    λ, U = eigen(Symmetric(M))
    a = sqrt.(c ./ λ)
    point(u, v) = U * (a .* [cos(u) * sin(v), sin(u) * sin(v), cos(v)])
    pts = [point(u, v) for u in range(0, 2π, length=n), v in range(0, π, length=n)]
    wireframe!(ax, getindex.(pts, 1), getindex.(pts, 2), getindex.(pts, 3), color=:black)
end

"""
    tangent_views(xc, θs) → [(azimuth, elevation), …]

Camera directions perpendicular to `xc`, so that the point `xc` lies on the
silhouette of the estimate. `θ` rotates the camera about `xc`, from the
horizontal (θ = 0) to straight above (θ = π/2).
"""
function tangent_views(xc, θs)
    a = normalize(xc)
    up = normalize([0, 0, 1] - a[3] * a)
    side = cross(a, up)
    return map(θs) do θ
        d = cos(θ) * side + sin(θ) * up
        (atan(d[2], d[1]), asin(clamp(d[3], -1, 1)))
    end
end

"""
    plot_doa_3d(est, M; title, lims, θs=(π/4, π/2, 3π/4), voxels=121) → Figure

The quadratic estimate {x'Mx ≤ c*} of a 3D system as a wireframe, with the
region {V̇ > 0} ∩ B_R in orange, from orthographic views stacked vertically.
The views look perpendicular to the direction of the contact point (the point
of {V̇ > 0} ∩ B_R with the smallest V), so the contact is on the silhouette.
"""
function plot_doa_3d(est, M; title, lims, θs=(π / 4, π / 2, 3π / 4), voxels=121)
    grid = range(lims..., length=voxels)
    points = [[x, y, z] for x in grid, y in grid, z in grid]
    positive = map(x -> est.Vdot(x) > 0 && norm(x) <= lims[2], points)
    contact = points[positive][argmin(est.V.(points[positive]))]

    with_theme(theme_latexfonts()) do
        # GLMakie cannot render a figure taller than the screen, so this one is
        # small and meant to be saved with a large px_per_unit.
        fig = Figure(size=(320, 220 * length(θs) + 150), fontsize=17)
        Label(fig[1, 1], title, fontsize=21, font=:bold)
        for (k, (azimuth, elevation)) in enumerate(tangent_views(contact, θs))
            ax = Axis3(fig[k+1, 1], limits=(lims..., lims..., lims...), aspect=(1, 1, 1),
                       perspectiveness=0.0, azimuth=azimuth, elevation=elevation,
                       viewmode=:fit, protrusions=0)
            volume!(ax, lims, lims, lims, Float32.(positive), algorithm=:iso, isovalue=1, isorange=0.5,
                    colormap=[VDOT_COLOR, VDOT_COLOR], colorrange=(0, 1))
            ellipsoid_wireframe!(ax, M, est.cstar)
            hidedecorations!(ax)  # without ticks the 3D labels pile up; the cross-sections carry them
        end
        Legend(fig[length(θs)+2, 1],
               [LineElement(color=:black, linewidth=2), PolyElement(color=VDOT_COLOR, strokecolor=:transparent)],
               [L"estimated stability region$$", L"$\frac{d\tilde{V}}{dt}>0$ region in $B_R$"],
               framevisible=false, labelsize=20, patchsize=(25, 15))
        return fig
    end
end
