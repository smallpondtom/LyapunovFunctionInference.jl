function plot_stability_radii(ρskp, ρstar, dims, theme)
    with_theme(theme) do
        fig = Figure(size=(800, 600))
        ax = Axis(fig[1, 1],
            xlabel=L"reduced dimensions, $r$", 
            ylabel=L"stability radii, $\rho$",
            yscale=log10, yticks=LogTicks(-4.0:2.0:18.0),
        )
        scatterlines!(ax, dims, ρskp, label=L"\rho_{\mathrm{SKP}}")
        scatterlines!(ax, dims, ρstar, label=L"\rho_*", linestyle=:dash)
        axislegend(ax, loc="upper right")
        display(fig)
        return fig
    end
end