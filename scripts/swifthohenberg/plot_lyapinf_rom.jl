"""
Figures of the SH23 LyapInf experiment, drawn from the files that
`lyapinf_rom.jl` saves in data/ (`plane_truths.jl` in data/planes/, and
`skp_reference.jl` the quadratic SKP levels), so
that the plots can be changed without rerunning the experiment: the
cross-sections of the estimates with the reference regions of the ROM and of
the FOM on the (x̂₁, x̂₂) plane, each with the ellipse of the quadratic (SKP
norm-bound) estimate of the ROM, computed from the quadratic function and
the same on the panels of every degree (purple, "Quadratic estimate"), on planes that only the larger ROMs have, and
on every coordinate plane of every ROM, and the threshold
amplitudes of centered wave packets. Mirrors scripts/nagumo/plot_lyapinf_rom.jl,
with the planes derived from the reduced dimensions in data/summary.csv
instead of fixed to r = 5 and 9.

Run from the repository root, after `lyapinf_rom.jl`, `plane_truths.jl` and `skp_reference.jl`:
    julia --project=scripts scripts/swifthohenberg/plot_lyapinf_rom.jl
"""

## Packages
using CairoMakie
using DelimitedFiles
using LinearAlgebra
using LyapunovFunctionInference
using MatrixEquations: lyapc
using Random
const LFI = LyapunovFunctionInference

## Helper functions (already loaded when this file is included by lyapinf_rom.jl)
isdefined(Main, :load_rom) || include("utilities.jl")
isdefined(Main, :doa_panel!) || include(joinpath(@__DIR__, "..", "benchmark", "visualization.jl"))
isdefined(Main, :plane_embedding) || include(joinpath(@__DIR__, "..", "utilities", "lyapinf_highdim.jl"))
isdefined(Main, :plot_estimate_grid) || include(joinpath(@__DIR__, "..", "utilities", "plot_highdim.jl"))

PLOTDIR = joinpath(@__DIR__, "plots"); mkpath(PLOTDIR)
DATADIR = joinpath(@__DIR__, "data")
PLANEDIR = joinpath(DATADIR, "planes")
TITLE = "SH23 OpInf ROMs"
PREFIX = "sh23"

## Saved data
settings = read_settings(joinpath(DATADIR, "settings.csv"))
R = settings["R"]
plane = (Int(settings["plane_1"]), Int(settings["plane_2"]))
table = read_columns(joinpath(DATADIR, "summary.csv"))
RS = unique(Int.(table["r"]))
roms = Dict(r => load_rom(DATADIR, r) for r in RS)

"Estimate of degree `degree` for the ROM of dimension r, rebuilt from its Gram matrix and level."
function load_estimate(r, degree, cstar)
    P = Matrix{Float64}(readdlm(joinpath(DATADIR, "gram_r$(r)_degree$(degree).csv"), ','))
    fR = q -> rom_rhs(roms[r])(R .* q) ./ R
    V, Vdot = LFI.sos_lyapunov_functions(P, r; f=fR)
    return (order=degree, P=P, cstar=cstar, R=R, Vs=V, V=q -> V(q ./ R), Vdot=q -> Vdot(q ./ R))
end
estimates = Dict(r => [load_estimate(r, Int(d), c) for (rr, d, c) in zip(table["r"], table["degree"], table["cstar"]) if Int(rr) == r]
                 for r in RS)

# Quadratic (SKP) estimate of every ROM (skp_reference.jl): the ellipse {q' P q < c} of the quadratic function, one per r,
# drawn on the panels of every degree
skp_table = read_columns(joinpath(DATADIR, "skp_reference.csv"))
"SKP level set `(P, cstar)` of the quadratic estimate of the ROM of dimension r, in the coordinates q."
function skp_set(r)
    P2 = first(est for est in estimates[r] if est.order == 2).P
    k = findfirst(i -> Int(skp_table["r"][i]) == r, eachindex(skp_table["r"]))
    return (P=P2 ./ R^2, cstar=skp_table["cstar_skp"][k])
end
skp = Dict(r => skp_set(r) for r in RS)
estimates = Dict(r => [merge(est, (skp=skp[r],)) for est in estimates[r]] for r in RS)

grid = vec(readdlm(joinpath(DATADIR, "plane_grid.csv"), ','))
load_mask(name) = (grid, grid, Matrix{Float64}(readdlm(joinpath(DATADIR, name), ',')) .== 1)
truths_rom = Dict(r => load_mask("plane_truth_rom_r$(r).csv") for r in RS)
truths_fom = Dict(r => load_mask("plane_truth_fom_r$(r).csv") for r in RS)

amplitudes = read_columns(joinpath(DATADIR, "threshold_amplitudes.csv"))
widths = amplitudes["width"]
Astar_fom = amplitudes["fom"]
Astar_rom = Dict(r => amplitudes["rom_r$(r)"] for r in RS)
A_cert = Dict(r => Dict(est.order => amplitudes["cert_r$(r)_degree$(est.order)"] for est in estimates[r]) for r in RS)
skp_amplitudes = read_columns(joinpath(DATADIR, "skp_amplitudes.csv"))
A_skp = Dict(r => skp_amplitudes["skp_r$(r)"] for r in RS)

## Cross-sections on the (x̂₁, x̂₂) plane: one row per degree, one column per r
"Row of the estimate grid for the ROM of dimension r on the plane `p`, with the reference regions `rom` and `fom`."
plane_row(r, p, rom, fom) = (f=q -> rom_rhs(roms[r])(plane_embedding(p, r)(q...))[[p...]],
                             embed=plane_embedding(p, r), plane=p, truth=rom, truth2=fom)
FOM_LABEL = L"FOM stability region$$"

rows = [plane_row(r, plane, truths_rom[r], truths_fom[r]) for r in RS]
fig = plot_estimate_grid(rows, [estimates[r] for r in RS]; transpose=true,
                         row_titles=[L"r = %$r" for r in RS], column_titles=[DEGREE_TITLES[est.order] for est in estimates[first(RS)]],
                         lims=(-R, R), labels=(L"\hat{x}_%$(plane[1])", L"\hat{x}_%$(plane[2])"), truth2_label=FOM_LABEL)
save(joinpath(PLOTDIR, "$(PREFIX)_cross_sections.png"), fig; px_per_unit=3)
save(joinpath(PLOTDIR, "$(PREFIX)_cross_sections.pdf"), fig)

## Cross-sections on the other coordinate planes (reference regions of plane_truths.jl)
if isfile(joinpath(PLANEDIR, "grid.csv"))
    pgrid = vec(readdlm(joinpath(PLANEDIR, "grid.csv"), ','))
    load_plane(name, r, (i, j)) = (pgrid, pgrid, Matrix{Float64}(readdlm(joinpath(PLANEDIR, "plane_truth_$(name)_r$(r)_q$(i)q$(j).csv"), ',')) .== 1)
    all_planes(r) = [(i, j) for i in 1:r for j in i+1:r]
    xlabel_hat(i) = L"\hat{x}_%$i"
    rsorted = sort(collect(RS))

    # The (x̂₁, x̂_m) plane with m the second-smallest dimension, which only the two larger ROMs have
    if length(rsorted) >= 2
        p = (1, rsorted[2])
        rs = filter(r -> r >= p[2], rsorted)
        rows = [plane_row(r, p, load_plane("rom", r, p), load_plane("fom", r, p)) for r in rs]
        fig = plot_estimate_grid(rows, [estimates[r] for r in rs]; title=TITLE,
                                 row_titles=[L"r = %$r" for r in rs], column_titles=[DEGREE_TITLES[est.order] for est in estimates[first(rs)]],
                                 lims=(-R, R), labels=(xlabel_hat(p[1]), xlabel_hat(p[2])), truth2_label=FOM_LABEL)
        save(joinpath(PLOTDIR, "$(PREFIX)_cross_sections_q1q$(p[2]).png"), fig; px_per_unit=3)
    end

    # Two planes through the last coordinate, which only the largest ROM has
    r = maximum(rsorted)
    ps = [(1, r), (2, r)]
    rows = [plane_row(r, p, load_plane("rom", r, p), load_plane("fom", r, p)) for p in ps]
    fig = plot_estimate_grid(rows, [estimates[r] for _ in ps]; title=L"SH23 OpInf ROM, $r = %$r$",
                             row_titles=[L"(\hat{x}_%$(p[1]), \hat{x}_%$(p[2]))" for p in ps],
                             column_titles=[DEGREE_TITLES[est.order] for est in estimates[r]],
                             lims=(-R, R), labels=[(xlabel_hat(p[1]), xlabel_hat(p[2])) for p in ps], truth2_label=FOM_LABEL)
    save(joinpath(PLOTDIR, "$(PREFIX)_cross_sections_q$(r).png"), fig; px_per_unit=3)

    # Every coordinate plane of every ROM (r = 3: one row of 3; r = 5: two rows of 5; otherwise 6 panels per row)
    for r in rsorted
        ps = all_planes(r)
        ncols = r == 3 ? 3 : r == 5 ? 5 : 6
        panel_size = r <= 6 ? 300 : 260
        fig = plot_plane_grid(rom_rhs(roms[r]), estimates[r], [load_plane("rom", r, p) for p in ps], ps, r;
                              title=L"SH23 OpInf ROM, $r = %$r$", lims=(-R, R), labels=[xlabel_hat(i) for i in 1:r], ncols,
                              truths2=[load_plane("fom", r, p) for p in ps], truth2_label=FOM_LABEL, vdot=true, skp=skp[r],
                              panel_size, labelsize=36)
        save(joinpath(PLOTDIR, "$(PREFIX)_cross_sections_all_r$(r).png"), fig; px_per_unit=2)
    end
end

## Threshold amplitudes of centered wave packets
"Threshold amplitudes of the packets against their envelope width: FOM, ROM, and the amplitudes certified by each estimate."
function plot_threshold_amplitudes()
    with_theme(theme_latexfonts()) do
        fig = Figure(fontsize=35)
        for (k, r) in enumerate(RS)
            ax = Axis(fig[2, k], title=L"r = %$r", xlabel=L"envelope width $w$", ylabel=k == 1 ? L"amplitude $A$" : "",
                      xlabelsize=AXIS_LABEL_SIZE, ylabelsize=AXIS_LABEL_SIZE, width=420, height=420)
            band!(ax, widths, zeros(length(widths)), Astar_fom, color=(TRUE_COLOR, 0.7))
            scatterlines!(ax, widths, Astar_fom, color=:black, linewidth=2, marker=:circle, markersize=14, label="FOM")
            scatterlines!(ax, widths, Astar_rom[r], color=:gray, linewidth=2, linestyle=:dash, marker=:rect, markersize=14, label="ROM")
            for est in estimates[r]
                lines!(ax, widths, A_cert[r][est.order], color=:black, linewidth=4,
                       linestyle=DEGREE_STYLES[est.order], label=DEGREE_LABELS[est.order])
            end
            lines!(ax, widths, A_skp[r], color=QUADRATIC_COLOR, linewidth=4, label=L"Quadratic SKP estimate$$")
            ylims!(ax, 0, 1.1 * maximum(Astar_fom))
        end
        Legend(fig[3, 1:length(RS)], first(contents(fig[2, 1])), orientation=:horizontal, nbanks=1, framevisible=false,
               labelsize=34, colgap=30, patchsize=(50, 30))
        trim!(fig.layout)
        resize_to_layout!(fig)
        return fig
    end
end
fig = plot_threshold_amplitudes()
save(joinpath(PLOTDIR, "$(PREFIX)_threshold_amplitudes.png"), fig; px_per_unit=3)
save(joinpath(PLOTDIR, "$(PREFIX)_threshold_amplitudes.pdf"), fig)
