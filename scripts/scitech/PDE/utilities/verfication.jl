function verify_stability_radius(ρ, ops, Vr, tspan, xspan, param_range, klgrf, integrator, plot_theme; 
                    max_iter=500, xticks=nothing, xlim=nothing, radius_factor=10)
    dim = size(Vrmax,2)
    with_theme(plot_theme) do
        fig = Figure(size=(1600, 800))
        ax1 = Axis(fig[1:2, 1], 
            xlabel=L"||\hat{x}_0||_{L^2}", ylabel=L"\mathrm{max}||\hat{x}(t_i)||_{L^2}",
            xlabelsize=28, ylabelsize=28,
            xticklabelsize=20, yticklabelsize=20,
        )
        ax2 = Axis(fig[1:2,1], 
            width=Relative(0.35), height=Relative(0.35), halign=0.2, valign=0.95,
            limits=(0, ρ * 3, 0, ρ * 3),
            leftspinevisible=true, bottomspinevisible=true, 
            rightspinevisible=true, topspinevisible=true,
            xticklabelsize=20, yticklabelsize=20,
        )
        ax3 = Axis(fig[1,2],
            xlabel=L"t", ylabel=L"\hat{x}_i(t)",
            title="Sampled trajectory with max norm",
            titlesize=30, xticklabelsize=20, yticklabelsize=20,
        )
        ax4 = Axis(fig[2,2],
            xlabel=L"t", ylabel=L"\hat{x}_i(t)",
            title=L"Sampled trajectory with NaNs but with min $||\hat{x}_0||_{L^2}",
            titlesize=30, xticklabelsize=20, yticklabelsize=20,
        )

        L = xspan[2] - xspan[1]
        est_soa_line_max = 0
        max_max_norm = 0
        max_max_states = nothing
        min_nan_norm = Inf 
        min_nan_states = nothing
        for _ in 1:max_iter
            # Choose parameters randomly for Gaussian random field
            _τ = rand(param_range[:τ])
            _α = rand(param_range[:α])
            _σ = rand(param_range[:σ])
            _N = rand(param_range[:N])
            
            # Generate initial condition
            klgrf.τ = _τ; klgrf.α = _α;
            ic = klgrf(xspan, _N, L, _σ)
            ic = Vr' * ic
            ic_norm = norm(ic)
            
            # Check if the initial condition is within the (stability radius * radius_factor)
            # if not skip the rest of the loop
            if !isnothing(radius_factor)
                if ic_norm > ρ * radius_factor
                    continue
                end
            end

            # Store the max ic_norm value to draw the y = x line
            est_soa_line_max = est_soa_line_max < ic_norm ? ic_norm : est_soa_line_max

            states = integrator(ops..., tspan, ic)
            # state_norms = norm.(eachcol(states), 2)
            # max_norm = maximum(state_norms)
            max_norm = norm(states[:, end])
            
            # Check if the maximum norm throughout the trajectory stays within the domain of attraction
            if ic_norm < ρ && max_norm < ρ
                scatter!(ax1, [ic_norm], [max_norm], marker=:circle, markersize=10, color=:green)
                scatter!(ax2, [ic_norm], [max_norm], marker=:circle, markersize=10, color=:green)
            elseif ic_norm > ρ &&  max_norm < ρ
                scatter!(ax1, [ic_norm], [max_norm], marker=:circle, markersize=10, color=:blue)
                scatter!(ax2, [ic_norm], [max_norm], marker=:circle, markersize=10, color=:blue)
            elseif ic_norm < ρ &&  max_norm > ρ
                scatter!(ax1, [ic_norm], [max_norm], marker=:circle, markersize=10, color=:orange)
                scatter!(ax2, [ic_norm], [max_norm], marker=:circle, markersize=10, color=:orange)
            else
                scatter!(ax1, [ic_norm], [max_norm], marker=:circle, markersize=10, color=:red)
                scatter!(ax2, [ic_norm], [max_norm], marker=:circle, markersize=10, color=:red)
            end

            if isnan(max_norm)
                @info "NaN detected"
                scatter!(ax1, [ic_norm], [ic_norm], marker=:circle, markersize=10, color=:black)
                if min_nan_norm > ic_norm
                    min_nan_norm = ic_norm
                    min_nan_states = states
                end
            else
                if max_max_norm < max_norm
                    max_max_norm = max_norm
                    max_max_states = states
                end
            end
        end
        vlines!(ax1, [ρ], color=:black, linestyle=:dash, linewidth=2, label=L"ρ_{\mathcal{A}}")
        hlines!(ax1, [ρ], color=:black, linestyle=:dash, linewidth=2, label="")
        vlines!(ax2, [ρ], color=:black, linestyle=:dash, linewidth=2, label=L"ρ_{\mathcal{A}}")
        hlines!(ax2, [ρ], color=:black, linestyle=:dash, linewidth=2, label="")

        lines!(ax1, [0, est_soa_line_max], [0, est_soa_line_max], linestyle=:dashdot, linewidth=2)
        lines!(ax2, [0, est_soa_line_max], [0, est_soa_line_max], linestyle=:dashdot, linewidth=2)

        if !isnothing(max_max_states)
            for i in 1:dim
                lines!(ax3, tspan, max_max_states[i, :])
            end
        end
        if !isnothing(min_nan_states)
            for i in 1:dim
                scatter!(ax4, tspan, min_nan_states[i, :])
            end
        end
        ax3.limits = (tspan[1], tspan[end], nothing, nothing)
        ax4.limits = (tspan[1], tspan[end], nothing, nothing)

        if !isnothing(xticks)
            ax1.xticks = xticks
        end
        if !isnothing(xlim)
            ax1.limits = (xlim..., 0, est_soa_line_max)
        else
            ax1.limits = (0, 1.1*est_soa_line_max, 0, est_soa_line_max)
        end
        return fig
    end
end