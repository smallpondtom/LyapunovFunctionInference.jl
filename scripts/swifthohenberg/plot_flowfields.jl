"""
Surface plots of the test trajectories of the SH23 OpInf ROM saved by
`flowfield_trajectories.jl`: the FOM field u(x, t), the ROM field V_r q(t),
and their absolute difference over the (x, t) plane, one figure per
trajectory. The FOM and ROM panels share one color range, symmetric about zero because the
SH23 field is signed (diverging colormap).

Run from the repository root, after `flowfield_trajectories.jl`:
    julia --project=scripts scripts/swifthohenberg/plot_flowfields.jl
"""

## Packages
using CairoMakie
using DelimitedFiles

PLOTDIR = joinpath(@__DIR__, "plots"); mkpath(PLOTDIR)
FFDIR = joinpath(@__DIR__, "data", "flowfields")

## Saved data
r = 7
x = vec(readdlm(joinpath(FFDIR, "x.csv"), ','))
load_field(name, tag) = Matrix{Float64}(readdlm(joinpath(FFDIR, "$(name)_r$(r)_$(tag).csv"), ','))

"""
    plot_flowfield_surfaces(x, t, U, Uhat; title, azimuth, elevation) → Figure

FOM field `U`, ROM field `Uhat` (space along rows, time along columns) and
their absolute difference as surfaces over the (x, t) plane; the height
and the color both encode the value, so no colorbar is drawn.
"""
function plot_flowfield_surfaces(x, t, U, Uhat; title, azimuth=1.75π, elevation=π / 6, panel_size=560)
    E = abs.(U .- Uhat)
    m = maximum(abs, [U; Uhat])
    clims = (-m, m)
    with_theme(theme_latexfonts()) do
        fig = Figure(fontsize=34, figure_padding=(10, 70, 10, 10))
        Label(fig[1, 1:3], title, fontsize=46, font=:bold)
        axis(k, ztitle, zlabel; zoff=72) = Axis3(fig[2, k], title=ztitle, titlesize=42, xlabel=L"x", ylabel=L"t", zlabel=zlabel,
                                        xlabelsize=44, ylabelsize=44, zlabelsize=44,
                                        azimuth=azimuth, elevation=elevation, width=panel_size, height=panel_size,
                                        viewmode=:fit, xlabeloffset=50, ylabeloffset=50, zlabeloffset=zoff,
                                        protrusions=(0, 105, 30, 30))
        ax1 = axis(1, "FOM", L"u")
        surface!(ax1, x, t, U, colormap=:balance, colorrange=clims)
        ax2 = axis(2, "OpInf ROM", L"u")
        surface!(ax2, x, t, Uhat, colormap=:balance, colorrange=clims)
        zlims!(ax1, clims...); zlims!(ax2, clims...)
        ax3 = axis(3, "absolute error", L"|u - \hat{u}|"; zoff=112)
        surface!(ax3, x, t, E, colormap=:magma, colorrange=(0, maximum(E)))
        colgap!(fig.layout, 25)
        resize_to_layout!(fig)
        return fig
    end
end

## Surfaces of the decaying and the escaping trajectory
for tag in ("decay", "escape")
    isfile(joinpath(FFDIR, "fom_r$(r)_$(tag).csv")) || continue
    t = vec(readdlm(joinpath(FFDIR, "t_r$(r)_$(tag).csv"), ','))
    fig = plot_flowfield_surfaces(x, t, load_field("fom", tag), load_field("rom", tag);
                                  title="Test trajectory ($(tag)), r = $(r)")
    save(joinpath(PLOTDIR, "flowfield_r$(r)_$(tag)_surface.png"), fig; px_per_unit=4)
end
