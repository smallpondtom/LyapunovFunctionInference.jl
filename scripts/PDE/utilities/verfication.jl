function verify_DoA(ρ, A, F, Vr, params, ic_func; max_iter=500, xticks=false, xlim=false, legend_loc=:top, ρ_factor=3)
    # Initialize the plot
    plt = plot()

    N = length(params)
    foo = zeros(N)
    est_DoA_line_max = 0
    # store_norms = zeros(max_iter, 2)
    for iter in 1:max_iter
        for (i, pr) in enumerate(params)
            foo[i] = rand(Uniform(pr[1], pr[2]), 1, 1)[1]
        end        
        ic_ = ic_func(foo...)
        ic_norm = norm(ic_)
        
        # Check if the initial condition is within the (DoA) * 3
        # if not skip the rest of the loop
        if ic_norm > ρ * ρ_factor
            continue
        end

        # Store the max ic_norm value to draw the y = x line
        est_DoA_line_max = est_DoA_line_max < ic_norm ? ic_norm : est_DoA_line_max

        states = burger.semiImplicitEuler(Ai, Fi, burger.t, Vr' * ic_)
        state_norms = norm.(eachcol(states), 2)
        max_norm = maximum(state_norms)
        
        # Store the data for later use
        # store_norms[iter, 1] = ic_norm
        # store_norms[iter, 2] = max_norm
        
        # Check if the maximum norm throughout the trajectory stays within the domain of attraction
        if ic_norm < ρ && max_norm < ρ
            scatter!(plt, [ic_norm], [max_norm], marker=(:circle, 4), color=:green3, label="")
        elseif ic_norm > ρ &&  max_norm < ρ
            scatter!(plt, [ic_norm], [max_norm], marker=(:circle, 4), color=:blue, label="")
        elseif ic_norm < ρ &&  max_norm > ρ
            scatter!(plt, [ic_norm], [max_norm], marker=(:circle, 4), color=:orange, label="")
        else
            scatter!(plt, [ic_norm], [max_norm], marker=(:circle, 4), color=:red, label="")
        end
    end
    vline!(plt, [ρ], color=:black, linestyle=:dash, linewidth=2, label=L"ρ_{\mathcal{A}}")
    hline!(plt, [ρ], color=:black, linestyle=:dash, linewidth=2, label="")
    plot!(plt, [0, est_DoA_line_max], [0, est_DoA_line_max], color=:lightcoral, linestyle=:dashdot, linewidth=2, label="")
    xlabel!(L"||\hat{x}_0||_{L^2}")
    ylabel!(L"\mathrm{max}||\hat{x}_i||_{L^2}")
    if xticks != false
        xticks!(plt, xticks)
    end
    if xlim != false
        xlims!(plt, xlim...)
    else
        xlims!(plt, 0, est_DoA_line_max)
    end
    ylims!(plt, 0, est_DoA_line_max)
    plot!(majorgrid=true, minorgrid=true, legend=legend_loc, legendfontsize=14, guidefontsize=14, tickfontsize=10, 
            fg_legend = :transparent, background_color_legend = :transparent)
    title!(latexstring("\$\\mathrm{Verify~Domain~of~Attraction}~(r=$r)\$"), textsize=4)

    return plt
end