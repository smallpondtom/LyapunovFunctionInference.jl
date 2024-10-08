# Plot the DoA result for a single Lyapunov function
function plot_cstar_convergence(c_all)
    fig1 = Figure(fontsize=20)
    ax1 = Axis(fig1[1,1],
        title="Level Convergence",
        ylabel=L"c_*",
        xlabel="Sample Number",
        xticks=0:(length(c_all)÷4):length(c_all),
    )
    lines!(ax1, 1:length(c_all), c_all)
    return fig1
end


function convergence_animation(ops, c_all, indices, x_sample, P, Vdot, xrange, yrange;
         heatmap_lb=-100, meshsize=1e-3, ax2title="Domain of Attraction Estimate", dims="Q",
         with_samples=true, anim_fname="convergence.gif")
    N = length(indices)

    fig = Figure(size=(1100, 600), fontsize=20)

    # Level Convergence
    ax1 = Axis(fig[1,1],
        title="Level Surface Convergence",
        ylabel=L"c_*",
        xlabel="Sample Number",
        # xticks=0:(length(c_all)÷4):length(c_all),
    )
    # Observables
    traj = Observable(Point2f[[indices[1],c_all[indices[1]]], [indices[2],c_all[indices[2]]]])
    c = Observable(Point2f(indices[1], c_all[indices[1]]))
    scatter!(ax1, c)
    lines!(ax1, traj)

    # RoA convergence
    ax2 = Axis(fig[1,2],
        title=ax2title,
        xlabel=L"x_1",
        ylabel=L"x_2",
        xlabelsize=35,
        ylabelsize=35,
        limits=(xrange..., yrange...),
        aspect=DataAspect()
    )
    # Heatmap to show area where Vdot <= 0
    xi, xf = xrange[1], xrange[2]
    yi, yf = yrange[1], yrange[2]
    xpoints = xi:meshsize:xf
    ypoints = yi:meshsize:yf

    data = [Vdot([x,y]) for x=xpoints, y=ypoints]
    hm = heatmap!(ax2, xpoints, ypoints, data, colorrange=(heatmap_lb,0), alpha=0.7, highclip=:transparent)
    Colorbar(fig[:, end+1], hm, label=L"\dot{V}(x) \leq 0")
    rowsize!(fig.layout, 1, ax2.scene.viewport[].widths[2])

    # Scatter plot of Monte Carlo samples
    samples = Observable(Point2f(x_sample[1,1], x_sample[2,1]))
    scatter!(ax2, samples)

    # Plot the Lyapunov function ellipse
    α = range(0, 2π, length=1000)
    Λ, V = eigen(P)
    a = sqrt(c_all[1]/Λ[1])
    b = sqrt(c_all[1]/Λ[2])
    M = (u,a,b) -> [a*cos(u), b*sin(u)]    # ellipse
    RM = (u,a,b) -> V * M.(u,a,b)      # rotated ellipsoid
    xyα = reduce(hcat, RM.(α,a,b))
    ellipse = Observable(Point2f[[xyα[1,i], xyα[2,i]] for i in 1:length(α)])
    l1 = lines!(ax2, ellipse, label="", color=:black, linewidth=5)

    # Plot the Minimal DoA with single radius
    xβ = (c,β) -> sqrt(c/maximum(Λ))*cos.(β)
    yβ = (c,β) -> sqrt(c/maximum(Λ))*sin.(β)
    circle = Observable(Point2f[[xβ(c_all[1],αi), yβ(c_all[1],αi)] for αi in α])
    l2 = lines!(ax2, circle, label="", color=:red, linestyle=:dash, linewidth=5)

    # Vector field of state trajectories
    f(x) = dims == "Q" ? Point2f( (ops.A*x + ops.A2u*(x ⊘ x)) ) : ( 
        (dims == "C") ? Point2f( (ops.A*x + ops.A3u*⊘(x,x,x)) ) : (
        (dims == "QC") ? Point2f( (A*x + ops.A2u*(x ⊘ x) + ops.A3u*⊘(x,x,x)) ) : Point2f(ops(x)))
    )
    streamplot!(ax2, f, xi..xf, yi..yf, arrow_size=10, colormap=:gray1)
    Legend(fig[2,:], [l1, l2], [L"\mathcal{S}_{c_*}", L"\mathcal{B}_{\rho_*}"],
            orientation=:horizontal, tellwidth=true, tellheight=true,
            framevisible=false, labelsize=35, linewidth=5, colgap=20, patchsize=(60,10))

    record(fig, anim_fname, 1:N, ) do i
        idx = indices[i]
        ci = c_all[idx]
        # ax1
        push!(traj[], [idx, ci])
        c[] = (idx, ci)
        autolimits!(ax1)
        traj[] = traj[]

        # ax2
        samples[] = Point2f(x_sample[1,idx], x_sample[2,idx])
        a = sqrt(ci/Λ[1])
        b = sqrt(ci/Λ[2])
        xyα = reduce(hcat, RM.(α,a,b))
        ellipse[] = Point2f[[xyα[1,i], xyα[2,i]] for i in 1:length(α)]
        circle[] = Point2f[[xβ(ci,αi), yβ(ci,αi)] for αi in α]
    end

    return fig
end


function plot_doa_results(ops, c_star, x_sample, P, Vdot, xrange, yrange;
         heatmap_lb=-100, meshsize=1e-3, ax2title="Domain of Attraction Estimate", dims="Q",
         with_samples=true, with_training_data=false, training_data=[], analytical_doa=nothing,
         poly_points=[], with_Vdot_area=true, with_streamplot=true, sample_true_doa=false, 
         integration_params=nothing, rr=0.1, sample_width=0.1, with_colorbar=true, mz=10, 
         axis_labels=[L"x_1", L"x_2"], with_ball=true, cmap=:Wistia)
    with_theme(theme_latexfonts()) do

        # Colorset
        colorset = Makie.categorical_colors(:tol_light,9)

        figsize = with_Vdot_area && with_colorbar ? (900,900) : with_ball ? (600, 700) : (700,700)
        fig2 = Figure(size=figsize, fontsize=35, figure_padding=(with_colorbar ? (0,10,0,0) : (-40,0,0,0)))
        ax2 = Axis(fig2[1,1],
            title=ax2title,
            xlabel=axis_labels[1],
            ylabel=axis_labels[2],
            xlabelsize=35,
            ylabelsize=35,
            aspect=DataAspect(),
            limits=(xrange..., yrange...)
        )
        # Heatmap to show area where Vdot <= 0
        xi, xf = xrange[1], xrange[2]
        yi, yf = yrange[1], yrange[2]
        xpoints = xi:meshsize:xf
        ypoints = yi:meshsize:yf


        # Plot the analytical DoA if provided
        if !isnothing(analytical_doa)
            # Sample the true DoA if provided
            if sample_true_doa
                f, ti, tf, dt, type = integration_params
                tmp_points = [[xi, yi] for xi in xrange[1]:sample_width:xrange[2], yi in yrange[1]:sample_width:yrange[2]]
                for x0 in tmp_points
                    data, _, _ = integrate_model(f, x0, ti, tf, dt, type, 2)
                    # Plot the sample if it is within the true DoA
                    if norm(data[:,end], 2) <= rr
                        scatter!(ax2, data[1,1], data[2,1], color=colorset[5], label="", strokewidth=0, alpha=0.7, markersize=mz)
                    end
                end
                bd = PolyElement(color=(colorset[5],0.7), strokecolor=:transparent, strokewidth=1)
            else
                lines!(ax2, analytical_doa[:,1], analytical_doa[:,2], color=colorset[5], linestyle=:solid, linewidth=3)
                poly!(ax2, Point2f[poly_points...], color=(colorset[5], 0.7), strokecolor=:transparent)
                bd = [PolyElement(color=(colorset[5],0.7), strokecolor=:transparent, strokewidth=1),
                LineElement(color=colorset[5], linestyle=:solid)]
            end
        end

        if with_Vdot_area
            data = [Vdot([x,y]) for x=xpoints, y=ypoints]
            hm = contour!(ax2, xpoints, ypoints, data, 
                alpha=0.2, levels=[0.0], linestyle=:dash,
                color=Makie.resample_cmap(cmap, 10)[end],
                linewidth=5
            )
            # hm = heatmap!(
            #     ax2, xpoints, ypoints, data, colorrange=(heatmap_lb,0), 
            #     # colormap=:hawaii, alpha=0.7, highclip=:transparent, lowclip=colorset[2]
            #     colormap=:hawaii, alpha=0.7, highclip=Makie.resample_cmap(:viridis, 5)[end], lowclip=:transparent
            # )
            if with_colorbar
                Colorbar(fig2[:, end+1], hm, label=L"\dot{V}(x) > 0")
                rowsize!(fig2.layout, 1, ax2.scene.viewport[].widths[2])
            end
        end



        # Scatter plot of Monte Carlo samples
        if with_samples
            scatter!(ax2, x_sample[1,:], x_sample[2,:], color=:red, alpha=0.6)
        end

        # Plot the Lyapunov function ellipse
        α = range(0, 2π, length=1000)
        Λ, V = eigen(P)
        a = sqrt(c_star/Λ[1])
        b = sqrt(c_star/Λ[2])
        M(u) = [a*cos(u), b*sin(u)]    # ellipse
        RM(u) = V * M.(u)      # rotated ellipsoid
        xyα = reduce(hcat, RM.(α))
        l1 = lines!(ax2, xyα[1,:], xyα[2,:], label="", color=:black, linewidth=5)

        # __old__ way to plot ellipse
        # θ = acos(dot(V[:,1], [1,0]) / (norm(V[:,1])))
        # xα = (α) -> sqrt(c_star/Λ[1])*cos(θ)*cos.(α) .+ sqrt(c_star/Λ[2])*sin(θ)*sin.(α)
        # yα = (α) -> -sqrt(c_star/Λ[1])*sin(θ)*cos.(α) .+ sqrt(c_star/Λ[2])*cos(θ)*sin.(α)
        # lines!(ax2, xα(α), yα(α), label="", color=:black, linewidth=2)

        # Plot the Minimal DoA with single radius
        if with_ball 
            xβ = (β) -> sqrt(c_star/maximum(Λ))*cos.(β)
            yβ = (β) -> sqrt(c_star/maximum(Λ))*sin.(β)
            l2 = lines!(ax2, xβ(α), yβ(α), label="", color=:red, linestyle=:solid, linewidth=5)
        end

        # Vector field of state trajectories
        if with_streamplot
            f(x) = dims == "Q" ? Point2f( (ops.A*x + ops.A2u*(x ⊘ x)) ) : ( 
                (dims == "C") ? Point2f( (ops.A*x + ops.A3u*⊘(x,x,x)) ) : (
                (dims == "QC") ? Point2f( (ops.A*x + ops.A2u*(x ⊘ x) + ops.A3u*⊘(x,x,x)) ) : Point2f(ops(x)))
            )
            streamplot!(ax2, f, xi..xf, yi..yf, arrow_size=10, colormap=:gray1, alpha=0.4, gridsize=(32,32,32))
        end

        # Plot the training data
        if with_training_data
            scatter!(ax2, training_data[1,:], training_data[2,:], color=:blue, alpha=0.7, markersize=7)
        end

        elem_3 = MarkerElement(color=:blue, marker=:circle, markersize=20, 
                            points=Point2f[(0.1, 0.5), (0.5, 0.5), (0.9, 0.5)])

        if with_ball
            elements = Any[l1, l2]
            labels = [L"estimated DoA$$", L"Stability Sphere$$"]
        else
            elements = Any[l1]
            labels = [L"estimated DoA$$"]
        end

        if with_training_data
            push!(elements, elem_3)
            push!(labels, L"training data$$")
        end

        if isnothing(analytical_doa)
            if with_colorbar
                Legend(fig2[2,:], elements, labels,
                        orientation=:horizontal, tellwidth=true, tellheight=true, nbanks=(with_colorbar ? 1 : with_ball ? 2 : 3),
                        framevisible=false, labelsize=35, linewidth=5, colgap=20, patchsize=(60,35))
            else
                if with_Vdot_area
                    # push!(labels, L"\frac{d\tilde{V}}{dt}>0")
                    # pol = PolyElement(color=(:yellow,0.4), strokecolor=:transparent, strokewidth=1)
                    # push!(elements, pol)
                    push!(labels, L"\frac{d\tilde{V}}{dt}=0")
                    ln = LineElement(color=(Makie.resample_cmap(cmap,10)[end]), linewidth=5, linestyle=:dash)
                    push!(elements, ln)
                end
                Legend(fig2[2,:], elements, labels,
                        orientation=:horizontal, tellwidth=true, tellheight=true, nbanks=(with_colorbar ? 1 : with_ball ? 2 : 3),
                        framevisible=false, labelsize=35, linewidth=5, colgap=20, patchsize=(60,35))
            end
        else
            push!(labels, L"true DoA$$")
            push!(elements, bd)
            if with_colorbar
                Legend(fig2[2,:], elements, labels,
                        orientation=:horizontal, tellwidth=true, tellheight=true, nbanks=2, 
                        framevisible=false, labelsize=35, linewidth=5, colgap=40, patchsize=(60,35))
            else
                if with_Vdot_area
                    # push!(labels, L"\frac{d\tilde{V}}{dt}> 0")
                    # pol = PolyElement(color=(:yellow,0.4), strokecolor=:transparent, strokewidth=1)
                    # push!(elements, pol)
                    push!(labels, L"\frac{d\tilde{V}}{dt}=0")
                    ln = LineElement(color=(Makie.resample_cmap(cmap,10)[end]), linewidth=5, linestyle=:dash)
                    push!(elements, ln)
                end
                Legend(fig2[2,:], elements, labels,
                        orientation=:horizontal, tellwidth=true, tellheight=true, 
                        nbanks=(with_training_data && with_Vdot_area ? 3 : with_ball || with_Vdot_area ? 2 : 1), 
                        framevisible=false, labelsize=35, linewidth=5, colgap=40, patchsize=(60,35))
            end
        end
        return fig2
    end
end



function plot_both_doa_results(ops, c_star1, c_star2, P1, P2, Vdot1, Vdot2, xrange, yrange;
         heatmap_lb=-100, meshsize=1e-3, ax1title="LyapInf", ax2title="NILyapInf", dims="Q",
         with_unadjusted_level=false, training_data=[], with_training_data=false)
    fig = Figure(size=(1800,1000))

    # LyapInf
    ax1 = Axis(fig[1,1],
        title=ax1title,
        xlabel=L"x_1",
        ylabel=L"x_2",
        xlabelsize=38,
        ylabelsize=38,
        titlesize=38,
        xticklabelsize=32,
        yticklabelsize=32,
        aspect=DataAspect()
    )
    # Heatmap to show area where Vdot <= 0
    xi, xf = xrange[1], xrange[2]
    yi, yf = yrange[1], yrange[2]
    xpoints = xi:meshsize:xf
    ypoints = yi:meshsize:yf

    data = [Vdot1([x,y]) for x=xpoints, y=ypoints]
    hm = heatmap!(ax1, xpoints, ypoints, data, colorrange=(heatmap_lb,0), alpha=0.7, highclip=:red)
    rowsize!(fig.layout, 1, ax1.scene.viewport[].widths[2])


    # Plot the Lyapunov function ellipse
    α = range(0, 2π, length=1000)
    Λ, V = eigen(P1)
    a = sqrt(c_star1/Λ[1])
    b = sqrt(c_star1/Λ[2])
    M = (u,a,b) -> [a*cos(u), b*sin(u)]    # ellipse
    RM = (u,a,b) -> V * M.(u,a,b)      # rotated ellipsoid
    xyα = reduce(hcat, RM.(α,a,b))
    lines!(ax1, xyα[1,:], xyα[2,:], label="", color=:black, linewidth=6)

    if with_unadjusted_level
        # Plot the unadjusted RoA
        a = sqrt(1/Λ[1])
        b = sqrt(1/Λ[2])
        xyα = reduce(hcat, RM.(α,a,b))
        lines!(ax1, xyα[1,:], xyα[2,:], label="", color=:fuchsia, linewidth=6)
    end

    # Plot the Minimal DoA with single radius
    xβ = (β) -> sqrt(c_star1/maximum(Λ))*cos.(β)
    yβ = (β) -> sqrt(c_star1/maximum(Λ))*sin.(β)
    lines!(ax1, xβ(α), yβ(α), label="", color=:red, linestyle=:dash, linewidth=6)

    # Vector field of state trajectories
    f(x) = dims == "Q" ? Point2f( (ops.A*x + ops.A2u*(x ⊘ x)) ) : ( 
        (dims == "C") ? Point2f( (ops.A*x + ops.A3u*⊘(x,x,x)) ) : (
        (dims == "QC") ? Point2f( (A*x + ops.A2u*(x ⊘ x) + ops.A3u*⊘(x,x,x)) ) : Point2f(ops(x)))
    )
    streamplot!(ax1, f, xi..xf, yi..yf, arrow_size=10, colormap=:gray1)

    # Plot the training data
    if with_training_data
        scatter!(ax1, training_data[1,:], training_data[2,:], color=:blue, alpha=0.6, markersize=7)
    end

    # NILyapInf
    ax2 = Axis(fig[1,2],
        title=ax2title,
        xlabel=L"x_1",
        xlabelsize=38,
        ylabelsize=38,
        titlesize=38,
        xticklabelsize=32,
        yticklabelsize=32,
        aspect=DataAspect()
    )

    data = [Vdot2([x,y]) for x=xpoints, y=ypoints]
    hm = heatmap!(ax2, xpoints, ypoints, data, colorrange=(heatmap_lb,0), alpha=0.7, highclip=:red)
    Colorbar(fig[:, end+1], hm, label=L"\dot{V}(x) \leq 0", labelsize=38, ticklabelsize=32)
    rowsize!(fig.layout, 1, ax2.scene.viewport[].widths[2])

    # Plot the Lyapunov function ellipse
    α = range(0, 2π, length=1000)
    Λ, V = eigen(P2)
    a = sqrt(c_star2/Λ[1])
    b = sqrt(c_star2/Λ[2])
    M = (u,a,b) -> [a*cos(u), b*sin(u)]    # ellipse
    RM = (u,a,b) -> V * M.(u,a,b)      # rotated ellipsoid
    xyα = reduce(hcat, RM.(α,a,b))
    line1 = lines!(ax2, xyα[1,:], xyα[2,:], label="", color=:black, linewidth=6)

    if with_unadjusted_level
        # Plot the unadjusted RoA
        a = sqrt(1/Λ[1])
        b = sqrt(1/Λ[2])
        xyα = reduce(hcat, RM.(α,a,b))
        line3 = lines!(ax2, xyα[1,:], xyα[2,:], label="", color=:fuchsia, linewidth=6)
    end

    # Plot the Minimal DoA with single radius
    xβ = (β) -> sqrt(c_star2/maximum(Λ))*cos.(β)
    yβ = (β) -> sqrt(c_star2/maximum(Λ))*sin.(β)
    line2 = lines!(ax2, xβ(α), yβ(α), label="", color=:red, linestyle=:dash, linewidth=6)
    streamplot!(ax2, f, xi..xf, yi..yf, arrow_size=10, colormap=:gray1)

    # Plot the training data
    if with_training_data
        scatter!(ax2, training_data[1,:], training_data[2,:], color=:blue, alpha=0.6, markersize=7)
    end

    elem = MarkerElement(color=:blue, marker=:circle, markersize=20, 
                    points=Point2f[(0.1,0.5),(0.3,0.5),(0.5, 0.5),(0.7,0.5),(0.9, 0.5)])
    if with_unadjusted_level
        Legend(fig[2,:], [line1, line2, line3, elem], [L"\mathcal{S}_{c_*}", L"\mathcal{B}_{\rho_*}", L"\mathcal{S}_{1}",
                L"training data$$"], orientation=:horizontal, tellwidth=true, tellheight=true,
                framevisible=false, labelsize=50, linewidth=10, colgap=100, patchsize=(200,10))
    else
        Legend(fig[2,:], [line1, line2, elem], [L"\mathcal{S}_{c_*}", L"\mathcal{B}_{\rho_*}", L"training data$$"],
                orientation=:horizontal, tellwidth=true, tellheight=true,
                framevisible=false, labelsize=50, linewidth=10, colgap=100, patchsize=(200,10))
    end

    return fig
end



# Plot the DoA results for 3D
function plot_doa_results_3D(ops, c_star, x_sample, P, Vdot, xrange, yrange, zrange;
         meshsize=1e-2, ax2title="Domain of Attraction Estimate", dims="Q",
         with_streamplot=true, with_samples=true, animate=false,
         with_training_data=false, training_data=[], with_Vdot_area=true)
    fig2 = Figure(size=(1000,900), fontsize=20)
    ax2 = Axis3(fig2[1,1],
        title=ax2title,
        xlabel=L"x_1", ylabel=L"x_2", zlabel=L"x_3",
        xlabelsize=25, ylabelsize=25, zlabelsize=25,
        limits=(xrange..., yrange..., zrange...),
        perspectiveness=0.2, azimuth=0.8π, elevation=0.05π, 
        aspect=(1,1,1)
    )
    # Heatmap to show area where Vdot <= 0
    xi, xf = xrange[1], xrange[2]
    yi, yf = yrange[1], yrange[2]
    zi, zf = zrange[1], zrange[2]
    xpoints = xi:meshsize:xf
    ypoints = yi:meshsize:yf
    zpoints = zi:meshsize:zf

    if with_Vdot_area
        data = [Vdot([x,y,z]) for x=xpoints, y=ypoints, z=zpoints]
        data = data .* (data .>= 0)
        # contour!(ax2, xpoints, ypoints, zpoints, data, 
        #     transparent=true,
        #     alpha=0.2, levels=contour_levels
        # )
        volume!(ax2, xpoints, ypoints, zpoints, data, 
            algorithm=:iso, isorange=0.5, colormap=:hsv,
            colorrange=(0,0.01)
        )
        # Colorbar(fig2[:, end+1], vol, label=L"\dot{V}(x) \leq 0")
        # rowsize!(fig2.layout, 1, ax2.scene.px_area[].widths[2])
    end

    # # Scatter plot of Monte Carlo samples
    if with_samples
        if !isnothing(x_sample)
            meshscatter!(ax2,
                x_sample[1,:], x_sample[2,:], x_sample[3,:], 
                markersize=0.025, color=:red,
                alpha=0.5,
            )
        end
    end

    # Plot the Lyapunov function ellipse
    Λ, V = eigen(P)
    a = sqrt(c_star/Λ[1])
    b = sqrt(c_star/Λ[2])
    c = sqrt(c_star/Λ[3])
    M(u,v) = [a*cos(u)*sin(v), b*sin(u)*sin(v), c*cos(v)]    # ellipsoid
    RM(u,v) = V * M(u,v)      # rotated ellipsoid
    u, v = range(0, 2π, length=20), range(0, π, length=20)
    xs, ys, zs = [[p[i] for p in RM.(u, v')] for i in 1:3]
    wireframe!(ax2, 
        xs, ys, zs, 
    )

    # Plot the Minimal DoA with single radius
    a = maximum(Λ)
    a = sqrt(c_star/a)
    mesh!(ax2, Sphere(Point3f(0,0,0), a), color=:green, alpha=0.5, transparency=true)

    # Vector field of state trajectories
    if with_streamplot
        f(x) = dims == "Q" ? Point3f( (ops.A*x + ops.A3u*(x ⊘ x)) ) : (
            (dims == "C") ? Point3f( (ops.A*x + ops.A3u*⊘(x,x,x)) ) : 
            Point3f( (ops.A*x + ops.A2u*(x ⊘ x) + ops.A3u*⊘(x,x,x)) )
        )
        streamplot!(
            ax2, f, xi..xf, yi..yf, zi..zf, arrow_size=0.08, colormap=:gray1,
            gridsize=(9,9),
        )
    end

    # Plot the training data
    if with_training_data
        scatter!(ax2, training_data[1,:], training_data[2,:], 
                 training_data[3,:], color=:orange, alpha=0.6, markersize=7)
    end

    if animate
        start_angle = 0.8π
        n_frames = 120
        ax2.viewmode = :fit # Prevent axis from resizing during animation
        record(fig2, "doa.gif", 1:n_frames) do frame
            ax2.azimuth[] = start_angle + 2pi * frame / n_frames
        end
    end

    return fig2
end


# Plot the DoA results for 3D
function plot_both_doa_results_3D(ops, c_star1, c_star2, P1, P2, Vdot1, Vdot2, xrange, yrange, zrange;
         meshsize=1e-2, ax1title="LyapInf", ax2title="NILyapInf", dims="Q", with_streamplot=true,
         with_training_data=false, training_data=[])
    fig = Figure(size=(1900,800))

    # LyapInf
    ax1 = Axis3(fig[1,1],
        title=ax1title,
        xlabel=L"x_1", ylabel=L"x_2", zlabel=L"x_3",
        xlabelsize=35, ylabelsize=35, zlabelsize=35,
        xticklabelsize=30, yticklabelsize=30, zticklabelsize=30,
        limits=(xrange..., yrange..., zrange...),
        perspectiveness=0.2, azimuth=0.8π, elevation=0.05π, 
        titlesize=40, titlegap=0.0,
        aspect=(1,1,1)
    )
    # Heatmap to show area where Vdot <= 0
    xi, xf = xrange[1], xrange[2]
    yi, yf = yrange[1], yrange[2]
    zi, zf = zrange[1], zrange[2]
    xpoints = xi:meshsize:xf
    ypoints = yi:meshsize:yf
    zpoints = zi:meshsize:zf

    data = [Vdot1([x,y,z]) for x=xpoints, y=ypoints, z=zpoints]
    data = data .* (data .>= 0)
    volume!(ax1, xpoints, ypoints, zpoints, data, 
        algorithm=:iso, isorange=0.5, colormap=:hsv,
        colorrange=(0,0.01)
    )

    # Plot the Lyapunov function ellipse
    Λ, V = eigen(P1)
    a = sqrt(c_star1/Λ[1])
    b = sqrt(c_star1/Λ[2])
    c = sqrt(c_star1/Λ[3])
    M = (u,v) -> [a*cos(u)*sin(v), b*sin(u)*sin(v), c*cos(v)]    # ellipsoid
    RM = (u,v) -> V * M(u,v)      # rotated ellipsoid
    u, v = range(0, 2π, length=20), range(0, π, length=20)
    xs, ys, zs = [[p[i] for p in RM.(u, v')] for i in 1:3]
    wireframe!(ax1, xs, ys, zs)

    # Plot the Minimal DoA with single radius
    a = maximum(Λ)
    a = sqrt(c_star1/a)
    mesh!(ax1, Sphere(Point3f(0,0,0), a), color=:green, alpha=0.5, transparency=true)

    # Plot the training data
    if with_training_data
        scatter!(ax1, training_data[1,:], training_data[2,:], 
                 training_data[3,:], color=:orange, alpha=0.6, markersize=7)
    end

    # NILyapInf
    ax2 = Axis3(fig[1,2],
        title=ax2title,
        xlabel=L"x_1", ylabel=L"x_2", zlabel=L"x_3",
        xlabelsize=35, ylabelsize=35, zlabelsize=35,
        xticklabelsize=30, yticklabelsize=30, zticklabelsize=30,
        limits=(xrange..., yrange..., zrange...),
        perspectiveness=0.2, azimuth=0.8π, elevation=0.05π, 
        titlesize=40, titlegap=-1.0,
        aspect=(1,1,1)
    )

    data = [Vdot2([x,y,z]) for x=xpoints, y=ypoints, z=zpoints]
    data = data .* (data .>= 0)
    volume!(ax2, xpoints, ypoints, zpoints, data, 
        algorithm=:iso, isorange=0.5, colormap=:hsv,
        colorrange=(0,0.01)
    )

    # Plot the Lyapunov function ellipse
    Λ, V = eigen(P2)
    a = sqrt(c_star2/Λ[1])
    b = sqrt(c_star2/Λ[2])
    c = sqrt(c_star2/Λ[3])
    M = (u,v) -> [a*cos(u)*sin(v), b*sin(u)*sin(v), c*cos(v)]    # ellipsoid
    RM = (u,v) -> V * M(u,v)      # rotated ellipsoid
    u, v = range(0, 2π, length=20), range(0, π, length=20)
    xs, ys, zs = [[p[i] for p in RM.(u, v')] for i in 1:3]
    wireframe!(ax2, xs, ys, zs)

    # Plot the Minimal DoA with single radius
    a = maximum(Λ)
    a = sqrt(c_star2/a)
    mesh!(ax2, Sphere(Point3f(0,0,0), a), color=:green, alpha=0.5, transparency=true)

    # Plot the training data
    if with_training_data
        scatter!(ax2, training_data[1,:], training_data[2,:], 
                 training_data[3,:], color=:orange, alpha=0.6, markersize=7)
    end

    # Vector field of state trajectories
    if with_streamplot
        f(x) = dims == "Q" ? Point3f( (ops.A*x + ops.A3u*(x ⊘ x)) ) : (
            (dims == "C") ? Point3f( (ops.A*x + ops.A3u*⊘(x,x,x)) ) : 
            Point3f( (ops.A*x + ops.A2u*(x ⊘ x) + ops.A3u*⊘(x,x,x)) )
        )
        streamplot!(
            ax1, f, xi..xf, yi..yf, zi..zf, arrow_size=0.08, colormap=:gray1,
            gridsize=(9,9),
        )
        streamplot!(
            ax2, f, xi..xf, yi..yf, zi..zf, arrow_size=0.08, colormap=:gray1,
            gridsize=(9,9),
        )
    end

    return fig
end




# Plot the DoA comparison for the intrusive and non-intrusive results 
function plot_doa_comparison_results(A, F, c_star1, c_star2, P1, P2, Vdot1, Vdot2, xrange, yrange, ρest; 
        heatmap_lb=-1000, meshsize=1e-3, dims=2)
    fig = Figure(size=(800,800), fontsize=20)
    ax2 = Axis(fig[1,1],
        title="Comparison of DoA",
        xlabel=L"x_1",
        ylabel=L"x_2",
        xlabelsize=25,
        ylabelsize=25,
        aspect=DataAspect()
    )
    # Heatmap to show area where Vdot <= 0
    xi, xf = xrange[1], xrange[2]
    yi, yf = yrange[1], yrange[2]
    xpoints = xi:meshsize:xf
    ypoints = yi:meshsize:yf

    data = [Vdot1([x,y]) for x=xpoints, y=ypoints]
    hm1 = heatmap!(ax2, xpoints, ypoints, data, colorrange=(heatmap_lb,0), 
        colormap=:blues, alpha=0.3, highclip=:transparent)

    data = [Vdot2([x,y]) for x=xpoints, y=ypoints]
    hm2 = heatmap!(ax2, xpoints, ypoints, data, colorrange=(heatmap_lb,0), 
        colormap=:greens, alpha=0.3, highclip=:transparent)

    # Plot the Lyapunov function ellipse of intrusive
    α = range(0, 2π, length=1000)
    Λ, V = eigen(P1)
    # θ = acos(dot(V[:,1], [1,0]) / (norm(V[:,1])))
    # xα = (α) -> sqrt(c_star1/Λ[1])*cos(θ)*cos.(α) .+ sqrt(c_star1/Λ[2])*sin(θ)*sin.(α)
    # yα = (α) -> -sqrt(c_star1/Λ[1])*sin(θ)*cos.(α) .+ sqrt(c_star1/Λ[2])*cos(θ)*sin.(α)
    # lines!(ax2, xα(α), yα(α), label="Intrusive", color=:blue, linewidth=2)

    # Plot the Minimal DoA with single radius
    xβ = (β) -> sqrt(c_star1/maximum(Λ))*cos.(β)
    yβ = (β) -> sqrt(c_star1/maximum(Λ))*sin.(β)
    lines!(ax2, xβ(α), yβ(α), label="Intrusive", color=:black, linestyle=:dash, linewidth=3)

    # Plot the Lyapunov function ellipse of non-intrusive
    Λ, V = eigen(P2)
    # θ = acos(dot(V[:,1], [1,0]) / (norm(V[:,1])))
    # xα = (α) -> sqrt(c_star2/Λ[1])*cos(θ)*cos.(α) .+ sqrt(c_star2/Λ[2])*sin(θ)*sin.(α)
    # yα = (α) -> -sqrt(c_star2/Λ[1])*sin(θ)*cos.(α) .+ sqrt(c_star2/Λ[2])*cos(θ)*sin.(α)
    # lines!(ax2, xα(α), yα(α), label="Non-Intrusive", color=:red, linewidth=2)

    # Plot the Minimal DoA with single radius
    xβ = (β) -> sqrt(c_star2/maximum(Λ))*cos.(β)
    yβ = (β) -> sqrt(c_star2/maximum(Λ))*sin.(β)
    lines!(ax2, xβ(α), yβ(α), label="Non-Intrusive", color=:red, linestyle=:dashdot, linewidth=3)

    # Plot the estimated stability radius
    xγ = (γ) -> ρest*cos.(γ)
    yγ = (γ) -> ρest*sin.(γ)
    lines!(ax2, xγ(α), yγ(α), label="SKP", color=:yellow, linewidth=3)

    # Vector field of state trajectories
    f(x) = dims == 2 ? Point2f( (A*x + F*(x ⊘ x)) ) : Point2f( (A*x + F*⊘(x,x,x)) )
    streamplot!(ax2, f, xi..xf, yi..yf, arrow_size=10, colormap=:bone)

    axislegend(position = :lb)

    return fig
end



function plot_doa_comparison_results_3d(ρ_int, ρ_nonint, ρ_skp, domain)
    # Initialize the plot
    fig = Figure(size=(1100,600), fontsize=20)
    ax = Axis3(fig[1,1],
        xlabel=L"x_1", ylabel=L"x_2", zlabel=L"x_3",
        xlabelsize=25, ylabelsize=25, zlabelsize=25,
        limits=(domain..., domain..., domain...),
        azimuth=1.3π,
        aspect=(1,1,1)
    )
    colsize!(fig.layout, 1, Aspect(1, 1.0))


    # Plot the spheres
    S = (a,u,v) -> [a*cos(u)*sin(v), a*sin(u)*sin(v), a*cos(v)]    # Sphere
    u, v = range(0, 2π, length=20), range(0, π, length=20)
    xs, ys, zs = [[p[i] for p in S.(ρ_int, u, v')] for i in 1:3]
    w1 = wireframe!(ax, xs, ys, zs, color=:blue3)
    xs, ys, zs = [[p[i] for p in S.(ρ_nonint, u, v')] for i in 1:3]
    w2 = wireframe!(ax, xs, ys, zs, color=:orange)
    xs, ys, zs = [[p[i] for p in S.(ρ_skp, u, v')] for i in 1:3]
    w3 = wireframe!(ax, xs, ys, zs, color=:red3)

    # Legend
    Legend(fig[1,2], [w1, w2, w3], ["Intrusive LyapInf", "Non-Intrusive LyapInf", "SKP"])

    return fig
end




# Function to verify the actual domain of attraction using Monte-Carlo sampling
function verify_doa(ρ_int, ρ_nonint, ρ_skp, integration_params, domain, max_iter; M=1, dim=2, rr=0.1)
    # Initialize the plot
    fig = Figure(size=(1000,600))
    ax = Axis(fig[1:3,1:3],
        xlabel=L"x_1",
        ylabel=L"x_2",
        xlabelsize=35,
        ylabelsize=35,
        xticklabelsize=30,
        yticklabelsize=30,
        limits=(domain..., domain...),
        aspect=1
    )
    colsize!(fig.layout, 1, Aspect(1, 1.0))

    ops, ti, tf, dt, type = integration_params
    ρ_est = Inf  # initialize the estimated DoA
    for _ in 1:max_iter
        lb, ub = domain
        x0 = (ub .- lb) .* rand(dim) .+ lb
        data, _, _ = integrate_model(ops, x0, ti, tf, dt, type, dim)
        δ = norm(data[:,1], 2)
        ϵ = maximum(norm.(eachcol(data), 2))
        ϵf = norm(data[:,end], 2)
        η = ϵ / δ

        # Plot the sample
        if η <= M && ϵf <= rr
            scatter!(ax, data[1,1], data[2,1], color=:green3, label="", strokewidth=0, alpha=0.9)
        else
            scatter!(ax, data[1,1], data[2,1], color=:red, label="", strokewidth=0, alpha=0.9)

            # Update the estimated DoA
            if ρ_est > δ
                ρ_est = δ
            end
        end
    end
    px = ρ_est * cos.(range(0, 2π, length=1000))
    py = ρ_est * sin.(range(0, 2π, length=1000))
    lines!(ax, px, py, color=:black, linestyle=:solid, linewidth=4, label="")
    px = ρ_int * cos.(range(0, 2π, length=1000))
    py = ρ_int * sin.(range(0, 2π, length=1000))
    lines!(ax, px, py, color=:blue3, linestyle=:dash, linewidth=4, label="")
    px = ρ_nonint * cos.(range(0, 2π, length=1000))
    py = ρ_nonint * sin.(range(0, 2π, length=1000))
    lines!(ax, px, py, color=:orange, linestyle=:dashdot, linewidth=4, label="")
    px = ρ_skp * cos.(range(0, 2π, length=1000))
    py = ρ_skp * sin.(range(0, 2π, length=1000))
    lines!(ax, px, py, color=:red3, linestyle=:solid, linewidth=4, label="")

    # Legend 
    elem1 = MarkerElement(color=:green3, markersize=15, marker=:circle, strokewidth=0)
    elem2 = MarkerElement(color=:red, markersize=15, marker=:circle, strokewidth=0)
    elem3 = LineElement(color=:black, linestyle=:solid, linewidth=3)
    elem4 = LineElement(color=:blue3, linestyle=:dash, linewidth=3)
    elem5 = LineElement(color=:orange, linestyle=:dashdot, linewidth=3)
    elem6 = LineElement(color=:red3, linestyle=:solid, linewidth=3)
    if M != 1
        Legend(fig[2,4:5],
            [elem1, elem2, elem3, elem4, elem5, elem6],
            [
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~\leq $ %$(M)$\Vert\textbf{x}_0\Vert_2$", 
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~>$ %$(M)$\Vert\textbf{x}_0\Vert_2$",
                L"MC Estimate SoA: %$(round(ρ_est,digits=4)) $$",
                L"LyapInf SoA: %$(round(ρ_int,digits=4)) $$",
                L"NILyapInf SoA: %$(round(ρ_nonint,digits=4)) $$",
                L"SKP-SoA: %$(round(ρ_skp,digits=4)) $$"
            ], L"Stability Radii $$", rowgap = 8, labelsize=25, titlesize=28
        )
    else
        Legend(fig[2,4:5],
            [elem1, elem2, elem3, elem4, elem5, elem6], 
            [
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~\leq~\Vert\textbf{x}_0\Vert_2$", 
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~>~\Vert\textbf{x}_0\Vert_2$",
                L"MC Estimate SoA: %$(round(ρ_est,digits=4)) $$",
                L"LyapInf SoA: %$(round(ρ_int,digits=4)) $$",
                L"NILyapInf SoA: %$(round(ρ_nonint,digits=4)) $$",
                L"SKP-SoA: %$(round(ρ_skp,digits=4)) $$"
            ], L"Stability Radii $$", rowgap = 8, labelsize=25, titlesize=28
        )
    end
    return ρ_est, fig
end


# Function to verify the actual domain of attraction using Monte-Carlo sampling for nonpolynomial nonlinear model
function verify_doa(ρ_nonint, integration_params, domain, max_iter; M=1, dim=2, rr=0.1)
    # Initialize the plot
    fig = Figure(size=(1000,600))
    ax = Axis(fig[1:3,1:3],
        xlabel=L"x_1",
        ylabel=L"x_2",
        xlabelsize=35,
        ylabelsize=35,
        xticklabelsize=30,
        yticklabelsize=30,
        limits=(domain..., domain...),
        aspect=1
    )
    colsize!(fig.layout, 1, Aspect(1, 1.0))

    ops, ti, tf, dt, type = integration_params
    ρ_est = Inf  # initialize the estimated DoA
    for _ in 1:max_iter
        lb, ub = domain
        x0 = (ub .- lb) .* rand(dim) .+ lb
        data, _, _ = integrate_model(ops, x0, ti, tf, dt, type, dim)
        δ = norm(data[:,1], 2)
        ϵ = maximum(norm.(eachcol(data), 2))
        ϵf = norm(data[:,end], 2)
        η = ϵ / δ

        # Plot the sample
        if η <= M && ϵf <= rr
            scatter!(ax, data[1,1], data[2,1], color=:green3, label="", strokewidth=0, alpha=0.9)
        else
            scatter!(ax, data[1,1], data[2,1], color=:red, label="", strokewidth=0, alpha=0.9)

            # Update the estimated DoA
            if ρ_est > δ
                ρ_est = δ
            end
        end
    end
    px = ρ_est * cos.(range(0, 2π, length=1000))
    py = ρ_est * sin.(range(0, 2π, length=1000))
    lines!(ax, px, py, color=:black, linestyle=:solid, linewidth=4, label="")
    px = ρ_nonint * cos.(range(0, 2π, length=1000))
    py = ρ_nonint * sin.(range(0, 2π, length=1000))
    lines!(ax, px, py, color=:orange, linestyle=:dashdot, linewidth=4, label="")

    # Legend 
    elem1 = MarkerElement(color=:green3, markersize=15, marker=:circle, strokewidth=0)
    elem2 = MarkerElement(color=:red, markersize=15, marker=:circle, strokewidth=0)
    elem3 = LineElement(color=:black, linestyle=:solid, linewidth=3)
    elem5 = LineElement(color=:orange, linestyle=:dashdot, linewidth=3)
    if M != 1
        Legend(fig[2,4:5],
            [elem1, elem2, elem3, elem5], 
            [
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~\leq $ %$(M)$\Vert\textbf{x}_0\Vert_2$", 
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~>$ %$(M)$\Vert\textbf{x}_0\Vert_2$",
                L"MC Estimate SoA: %$(round(ρ_est,digits=4)) $$",
                L"NILyapInf SoA: %$(round(ρ_nonint,digits=4)) $$",
            ], L"Stability Radii $$", rowgap = 8, labelsize=25, titlesize=28
        )
    else
        Legend(fig[2,4:5],
            [elem1, elem2, elem3, elem5], 
            [
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~\leq~\Vert\textbf{x}_0\Vert_2$", 
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~>~\Vert\textbf{x}_0\Vert_2$",
                L"MC Estimate SoA: %$(round(ρ_est,digits=4)) $$",
                L"NILyapInf SoA: %$(round(ρ_nonint,digits=4)) $$",
            ], L"Stability Radii $$", rowgap = 8, labelsize=25, titlesize=28
        )
    end
    return ρ_est, fig
end



function verify_doa_3D(ρ_int, ρ_nonint, ρ_skp, integration_params, domain, max_iter; 
                        M=1, dim=3, animate=false, show_samples_3d=false, every_k_loop_sample_2d=4)
    # Initialize the plot
    fig = Figure(size=(1050,1000), fontsize=22)
    ax11 = Axis(fig[1:2,6:7],
        xlabel=L"x_1", ylabel=L"x_2",
        xlabelsize=25, ylabelsize=25,
        limits=(domain..., domain...),
        aspect=DataAspect()
    )
    ax12 = Axis(fig[3:4,6:7],
        xlabel=L"x_1", ylabel=L"x_3",
        xlabelsize=25, ylabelsize=25,
        limits=(domain..., domain...),
        aspect=DataAspect()
    )
    ax13 = Axis(fig[5:6,6:7],
        xlabel=L"x_2", ylabel=L"x_3",
        xlabelsize=25, ylabelsize=25,
        limits=(domain..., domain...),
        aspect=DataAspect()
    )
    ax2 = Axis3(fig[3:6,1:5],
        xlabel=L"x_1", ylabel=L"x_2", zlabel=L"x_3",
        xlabelsize=25, ylabelsize=25, zlabelsize=25,
        limits=(domain..., domain..., domain...),
        azimuth=0.8π, elevation=0.05π,
        aspect=(1,1,1)
    )
    # colsize!(fig.layout, 1, Aspect(1, 1.0))
    colsize!(fig.layout, 5, Aspect(1, 1))
    colsize!(fig.layout, 6, Aspect(1, 1))


    ops, ti, tf, dt, type = integration_params
    ρ_est = Inf  # initialize the estimated DoA
    for iter in 1:max_iter
        # Plot the 3D sample
        lb, ub = domain
        x0 = (ub .- lb) .* rand(dim) .+ lb
        data, _, _ = integrate_model(ops, x0, ti, tf, dt, type, dim)
        δ = norm(data[:,1], 2)
        ϵ = maximum(norm.(eachcol(data), 2))
        η = ϵ / δ
        if η <= M
            # if show_samples_3d 
            #     meshscatter!(
            #         ax2, data[1,1], data[2,1], data[3,1], 
            #         color=:green3, label="", strokewidth=0, markersize=0.08, alpha=0.05,
            #         lightposition=Vec3f(10, 5, 2),
            #         ambient=Vec3f(0.95, 0.95, 0.95),
            #         backlight=1.0f0
            #     )
            # end
        else
            if show_samples_3d
                meshscatter!(
                    ax2, data[1,1], data[2,1], data[3,1], 
                    color=:red, label="", strokewidth=0, markersize=0.08, alpha=0.4,
                    lightposition=Vec3f(10, 5, 2),
                    ambient=Vec3f(0.95, 0.95, 0.95),
                    backlight=1.0f0
                )
            end
            # Update the estimated DoA
            if ρ_est > δ
                ρ_est = δ
            end
        end

        if iter % every_k_loop_sample_2d == 0
            # Plot the 2D samples
            data, _, _ = integrate_model(ops, [x0[1], x0[2], 0.0], ti, tf, dt, type, dim)
            δ = norm(data[:,1], 2)
            ϵ = maximum(norm.(eachcol(data), 2))
            η = ϵ / δ
            if η <= M
                scatter!(ax11, data[1,1], data[2,1], color=:green3, label="", strokewidth=0) 
            else
                scatter!(ax11, data[1,1], data[2,1], color=:red, label="", strokewidth=0)
            end

            data, _, _ = integrate_model(ops, [x0[1], 0.0, x0[3]], ti, tf, dt, type, dim)
            δ = norm(data[:,1], 2)
            ϵ = maximum(norm.(eachcol(data), 2))
            η = ϵ / δ
            if η <= M
                scatter!(ax12, data[1,1], data[3,1], color=:green3, label="", strokewidth=0) 
            else
                scatter!(ax12, data[1,1], data[3,1], color=:red, label="", strokewidth=0)
            end

            data, _, _ = integrate_model(ops, [0.0, x0[2], x0[3]], ti, tf, dt, type, dim)
            δ = norm(data[:,1], 2)
            ϵ = maximum(norm.(eachcol(data), 2))
            η = ϵ / δ
            if η <= M
                scatter!(ax13, data[2,1], data[3,1], color=:green3, label="", strokewidth=0) 
            else
                scatter!(ax13, data[2,1], data[3,1], color=:red, label="", strokewidth=0)
            end
        end
    end



    # Plot the spheres
    S = (a,u,v) -> [a*cos(u)*sin(v), a*sin(u)*sin(v), a*cos(v)]    # Sphere
    u, v = range(0, 2π, length=20), range(0, π, length=20)
    xs, ys, zs = [[p[i] for p in S.(ρ_int, u, v')] for i in 1:3]
    wireframe!(ax2, xs, ys, zs, color=:blue3)
    xs, ys, zs = [[p[i] for p in S.(ρ_nonint, u, v')] for i in 1:3]
    wireframe!(ax2, xs, ys, zs, color=:orange)
    xs, ys, zs = [[p[i] for p in S.(ρ_est, u, v')] for i in 1:3]
    wireframe!(ax2, xs, ys, zs, color=:black)
    xs, ys, zs = [[p[i] for p in S.(ρ_skp, u, v')] for i in 1:3]
    wireframe!(ax2, xs, ys, zs, color=:red3)

    # Plot the circles
    px = (ρ) -> ρ * cos.(range(0, 2π, length=1000))
    py = (ρ) -> ρ * sin.(range(0, 2π, length=1000))
    for ax in [ax11, ax12, ax13]
        lines!(ax, px(ρ_est), py(ρ_est), color=:black, linestyle=:solid, linewidth=3, label="")
        lines!(ax, px(ρ_int), py(ρ_int), color=:blue3, linestyle=:dash, linewidth=3, label="")
        lines!(ax, px(ρ_nonint), py(ρ_nonint), color=:orange, linestyle=:dash, linewidth=3, label="")
        lines!(ax, px(ρ_skp), py(ρ_skp), color=:red3, linestyle=:solid, linewidth=3, label="")
    end

    # mesh!(Sphere(Point3f(0,0,0), ρ_int), color=:blue3, alpha=0.3)
    # mesh!(Sphere(Point3f(0,0,0), ρ_nonint), color=:orange, alpha=0.3)
    # mesh!(Sphere(Point3f(0,0,0), ρ_est), color="black", alpha=0.3)

    # Legend 
    elem1 = MarkerElement(color=:green3, markersize=10, marker=:circle, strokewidth=0)
    elem2 = MarkerElement(color=:red, markersize=10, marker=:circle, strokewidth=0)
    elem3 = PolyElement(color=:black, strokecolor=:transparent)
    elem4 = PolyElement(color=:blue3, strokecolor=:transparent)
    elem5 = PolyElement(color=:orange, strokecolor=:transparent)
    elem6 = PolyElement(color=:red3, strokecolor=:transparent)
    if show_samples_3d
        elements = [elem1, elem2, elem3, elem4, elem5, elem6]
        if M != 1
            labels = [
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~\leq $ %$(M)$\Vert\textbf{x}_0\Vert_2$", 
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~>$ %$(M)$\Vert\textbf{x}_0\Vert_2$",
                L"MC Estimate SoA: %$(round(ρ_est,digits=4)) $$",
                L"LyapInf SoA: %$(round(ρ_int,digits=4)) $$",
                L"NILyapInf SoA: %$(round(ρ_nonint,digits=4)) $$",
                L"SKP-SoA: %$(round(ρ_skp,digits=4)) $$"
            ]
        else
            labels = [
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~\leq~\Vert\textbf{x}_0\Vert_2$", 
                L"$\max\Vert\textbf{x}(t)\Vert_2 ~>~\Vert\textbf{x}_0\Vert_2$",
                L"MC Estimate SoA: %$(round(ρ_est,digits=4)) $$",
                L"LyapInf SoA: %$(round(ρ_int,digits=4)) $$",
                L"NILyapInf SoA: %$(round(ρ_nonint,digits=4)) $$",
                L"SKP-SoA: %$(round(ρ_skp,digits=4)) $$"
            ]
        end
    else
        elements = [elem3, elem4, elem5, elem6]
        labels = [
            L"MC Estimate SoA: %$(round(ρ_est,digits=4)) $$",
            L"LyapInf SoA: %$(round(ρ_int,digits=4)) $$",
            L"NILyapInf SoA: %$(round(ρ_nonint,digits=4)) $$",
            L"SKP-SoA: %$(round(ρ_skp,digits=4)) $$"
        ]
    end
    Legend(fig[1:2,1:5], elements, labels, L"Stability Radii $$", rowgap = 8, titlesize=28, labelsize=25)

    if animate
        start_angle = 0.8π
        n_frames = 120
        ax.viewmode = :fit # Prevent axis from resizing during animation
        record(fig, "doa_verify.gif", 1:n_frames) do frame
            ax.azimuth[] = start_angle + 2pi * frame / n_frames
        end
    end

    return ρ_est, fig
end


function plot_combine_3d(c_star, ρ_int, P, Vdot, xrange, yrange, zrange, integration_params, max_iter;
                         meshsize=1e-2, ax2title="Domain of Attraction Estimate", dims="Q", 
                         training_data=[], dim=3, δ=0.1, views=[0.2,0.8π,0.05π])
    # Initialize the plot
    fig = Figure(size=(1200,1100))

    # Cross-sections of each 2D plane
    ax11 = Axis(fig[5:6,1:2],
        xlabel=L"x_1", ylabel=L"x_2",
        xlabelsize=30, ylabelsize=30,
        limits=(xrange..., yrange...),
        aspect=DataAspect()
    )
    ax12 = Axis(fig[5:6,3:4],
        xlabel=L"x_1", ylabel=L"x_3",
        xlabelsize=30, ylabelsize=30,
        limits=(xrange..., zrange...),
        aspect=DataAspect()
    )
    ax13 = Axis(fig[5:6,5:6],
        xlabel=L"x_2", ylabel=L"x_3",
        xlabelsize=30, ylabelsize=30,
        limits=(yrange..., zrange...),
        aspect=DataAspect()
    )

    # 3D plot
    ax2 = Axis3(fig[1:4,1:4],
        title=ax2title, titlesize=32, titlegap=0.0,
        xlabel=L"x_1", ylabel=L"x_2", zlabel=L"x_3",
        xlabelsize=30, ylabelsize=30, zlabelsize=30,
        limits=(xrange..., yrange..., zrange...),
        perspectiveness=views[1], azimuth=views[2], elevation=views[3], 
        aspect=(1,1,1)
    )
    # colsize!(fig.layout, 1, Aspect(1, 1.0))
    colsize!(fig.layout, 5, Aspect(1, 1))
    colsize!(fig.layout, 6, Aspect(1, 1))


    #####################
    # Details of 3D plot 
    #####################
    xi, xf = xrange[1], xrange[2]
    yi, yf = yrange[1], yrange[2]
    zi, zf = zrange[1], zrange[2]
    xpoints = xi:meshsize:xf
    ypoints = yi:meshsize:yf
    zpoints = zi:meshsize:zf

    # Heatmap to show area where Vdot > 0
    data = [Vdot([x,y,z]) for x=xpoints, y=ypoints, z=zpoints]
    data = data .* (data .>= 0)
    volume!(ax2, xpoints, ypoints, zpoints, data, 
        algorithm=:iso, isorange=0.5, colormap=:hsv,
        colorrange=(0,0.01)
    )

    # Plot the Lyapunov function ellipse
    Λ, V = eigen(P)
    a = sqrt(c_star/Λ[1])
    b = sqrt(c_star/Λ[2])
    c = sqrt(c_star/Λ[3])
    M(u,v) = [a*cos(u)*sin(v), b*sin(u)*sin(v), c*cos(v)]  # ellipsoid
    RM(u,v) = V * M(u,v)  # rotated ellipsoid
    u, v = range(0, 2π, length=20), range(0, π, length=20)
    xs, ys, zs = [[p[i] for p in RM.(u, v')] for i in 1:3]
    wireframe!(ax2, 
        xs, ys, zs, color=:deepskyblue
    )

    # Plot the Minimal DoA with single radius
    foo = maximum(Λ)
    foo = sqrt(c_star/foo)
    mesh!(ax2, Sphere(Point3f(0,0,0), foo), color=:green, alpha=0.5, transparency=true)

    # Plot the training data
    if !isempty(training_data)
        scatter!(ax2, training_data[1,:], training_data[2,:], 
                training_data[3,:], color=:orange, alpha=0.6, markersize=7)
    end

    ####################
    # 2D cross-sections 
    ####################
    ops, ti, tf, dt, type = integration_params
    for _ in 1:max_iter
        lb, ub = xrange
        x0 = (ub .- lb) .* rand() .+ lb
        lb, ub = yrange
        y0 = (ub .- lb) .* rand() .+ lb
        lb, ub = zrange
        z0 = (ub .- lb) .* rand() .+ lb

        # Plot the 2D samples
        data, _, _ = integrate_model(ops, [x0, y0, 0.0], ti, tf, dt, type, dim)
        ϵf = norm(data[:,end], 2)
        if ϵf <= δ
            scatter!(ax11, x0, y0, color=:green, label="", strokewidth=0) 
        else
            scatter!(ax11, x0, y0, color=:red, label="", strokewidth=0)
        end

        data, _, _ = integrate_model(ops, [x0, 0.0, z0], ti, tf, dt, type, dim)
        ϵf = norm(data[:,end], 2)
        if ϵf <= δ
            scatter!(ax12, x0, z0, color=:green, label="", strokewidth=0) 
        else
            scatter!(ax12, x0, z0, color=:red, label="", strokewidth=0)
        end

        data, _, _ = integrate_model(ops, [0.0, y0, z0], ti, tf, dt, type, dim)
        ϵf = norm(data[:,end], 2)
        if ϵf <= δ
            scatter!(ax13, y0, z0, color=:green, label="", strokewidth=0) 
        else
            scatter!(ax13, y0, z0, color=:red, label="", strokewidth=0)
        end
    end

    # Plot the circles
    px = (ρ) -> ρ * cos.(range(0, 2π, length=1000))
    py = (ρ) -> ρ * sin.(range(0, 2π, length=1000))
    for ax in [ax11, ax12, ax13]
        lines!(ax, px(ρ_int), py(ρ_int), color=:black, linestyle=:solid, linewidth=6, label="")
    end

    # Plot the ellipses
    # u = range(0, 2π, length=100)
    # xs = a * cos.(u)
    # ys = b * sin.(u)
    # pts = V * [xs'; ys'; zeros(length(u))']
    # lines!(ax11, pts[1,:], pts[2,:], color=:deepskyblue, linestyle=:dash, linewidth=6, label="")
    u = range(0, 2π, length=100)
    rho = (θ) -> sqrt.(c_star ./ (P[1,1]*cos.(θ).^2 + 2*P[1,2]*cos.(θ).*sin.(θ) + P[2,2]*sin.(θ).^2))
    xs = (θ) -> rho(θ) .* cos.(θ)
    ys = (θ) -> rho(θ) .* sin.(θ)
    lines!(ax11, xs(u), ys(u), color=:deepskyblue, linestyle=:solid, linewidth=6, label="")

    # v = range(0, 2π, length=100)
    # xs = a * sin.(v)
    # zs = c * cos.(v)
    # pts = V * [xs'; zeros(length(v))'; zs']
    # lines!(ax12, pts[1,:], pts[3,:], color=:deepskyblue, linestyle=:dash, linewidth=6, label="")
    u = range(0, 2π, length=100)
    rho = (θ) -> sqrt.(c_star ./ (P[1,1]*cos.(θ).^2 + 2*P[1,3]*cos.(θ).*sin.(θ) + P[3,3]*sin.(θ).^2))
    xs = (θ) -> rho(θ) .* cos.(θ)
    zs = (θ) -> rho(θ) .* sin.(θ)
    lines!(ax12, xs(u), zs(u), color=:deepskyblue, linestyle=:solid, linewidth=6, label="")

    # ys = b * sin.(v)
    # zs = c * cos.(v)
    # pts = V * [zeros(length(v))'; ys'; zs']
    # lines!(ax13, pts[2,:], pts[3,:], color=:deepskyblue, linestyle=:dash, linewidth=6, label="")
    u = range(0, 2π, length=100)
    rho = (θ) -> sqrt.(c_star ./ (P[2,2]*cos.(θ).^2 + 2*P[2,3]*cos.(θ).*sin.(θ) + P[3,3]*sin.(θ).^2))
    ys = (θ) -> rho(θ) .* cos.(θ)
    zs = (θ) -> rho(θ) .* sin.(θ)
    lines!(ax13, ys(u), zs(u), color=:deepskyblue, linestyle=:solid, linewidth=6, label="")


    # Legend 
    elem1 = LineElement(
        color=:deepskyblue, strokecolor=:transparent, linewidth=3, linestyle=:solid,
        points=Point2f[
            (0,0), (1,0), (1,1), (0,1), (0,0),
            (0.5,0.0), (0.5,1.0), (0.0,1.0), (0.0,0.5), (1.0,0.5)
        ]
    )
    elem2 = PolyElement(color=:green, strokecolor=:transparent)
    elem3 = PolyElement(color=:red, strokecolor=:transparent)
    elem4 = MarkerElement(color=:orange, markersize=25, marker=:circle, strokewidth=0)
    if !isempty(training_data)
        group_3d = [elem1, elem2, elem3, elem4]
        labels_3d = [
            L"\partial\mathcal{D}(c_*)", 
            L"\partial\mathcal{B}_{\rho_*}",
            L"\frac{d\tilde{V}}{dt}>0",
            L"Training Data$$",
        ]
    else
        group_3d = [elem1, elem2, elem3]
        labels_3d = [
            L"\partial\mathcal{D}(c_*)", 
            L"\partial\mathcal{B}_{\rho_*}",
            L"\frac{d\tilde{V}}{dt}>0",
        ]
    end

    elem5 = MarkerElement(color=:green, markersize=25, marker=:circle, strokewidth=0)
    elem6 = MarkerElement(color=:red, markersize=25, marker=:circle, strokewidth=0)
    elem7 = LineElement(color=:deepskyblue, linestyle=:solid, linewidth=8)
    elem8 = LineElement(color=:black, linestyle=:solid, linewidth=8)
    group_2d = [elem5, elem6, elem7, elem8]
    labels_2d = [
        L"\textbf{x} \in \mathcal{D}_0", 
        L"\textbf{x}~\notin~\mathcal{D}_0", 
        L"\partial\mathcal{D}(c_*)", 
        L"\partial\mathcal{B}_{\rho_*}"
    ]
    Legend(fig[1:4,5:6], 
        [group_3d, group_2d], [labels_3d, labels_2d], 
        ["3D", "2D Planes"],
        rowgap=10, labelsize=35, groupgap=60, titlesize=28, 
        labelhalign=:left, patchsize=(40,40), 
        padding=(10.0f0, 10.0f0, 10.0f0, 10.0f0)
    )

    return fig
end


function plot_3d_crosssections(c_star, ρ_int, P, Vdot, xrange, yrange, zrange, integration_params, max_iter;
                               meshsize=1e-2, ax2title="", dims="Q", dim=3, δ=0.1,
                               f=nothing)
    # Initialize the plot
    fig = Figure(size=(1000,450))

    # Colorset
    colorset = Makie.categorical_colors(:tol_light,9)

    # Cross-sections of each 2D plane
    ax11 = Axis(fig[1:3,1],
        xlabel=L"x_1", ylabel=L"x_2",
        xlabelsize=30, ylabelsize=30,
        limits=(xrange..., yrange...),
        aspect=DataAspect()
    )
    ax12 = Axis(fig[1:3,2],
        xlabel=L"x_1", ylabel=L"x_3",
        xlabelsize=30, ylabelsize=30,
        limits=(xrange..., zrange...),
        aspect=DataAspect()
    )
    ax13 = Axis(fig[1:3,3],
        xlabel=L"x_2", ylabel=L"x_3",
        xlabelsize=30, ylabelsize=30,
        limits=(yrange..., zrange...),
        aspect=DataAspect()
    )

    #####################
    # Details of 3D plot 
    #####################
    xi, xf = xrange[1], xrange[2]
    yi, yf = yrange[1], yrange[2]
    zi, zf = zrange[1], zrange[2]
    xpoints = xi:meshsize:xf
    ypoints = yi:meshsize:yf
    zpoints = zi:meshsize:zf

    # Plot the Lyapunov function ellipse
    Λ, V = eigen(P)
    a = sqrt(c_star/Λ[1])
    b = sqrt(c_star/Λ[2])
    c = sqrt(c_star/Λ[3])
    M(u,v) = [a*cos(u)*sin(v), b*sin(u)*sin(v), c*cos(v)]  # ellipsoid
    RM(u,v) = V * M(u,v)  # rotated ellipsoid
    u, v = range(0, 2π, length=20), range(0, π, length=20)
    xs, ys, zs = [[p[i] for p in RM.(u, v')] for i in 1:3]

    ####################
    # 2D cross-sections 
    ####################
    ops, ti, tf, dt, type = integration_params
    for _ in 1:max_iter
        lb, ub = xrange
        x0 = (ub .- lb) .* rand() .+ lb
        lb, ub = yrange
        y0 = (ub .- lb) .* rand() .+ lb
        lb, ub = zrange
        z0 = (ub .- lb) .* rand() .+ lb

        # Plot the 2D samples
        data, _, _ = integrate_model(ops, [x0, y0, 0.0], ti, tf, dt, type, dim)
        ϵf = norm(data[:,end], 2)
        if ϵf <= δ
            scatter!(ax11, x0, y0, color=colorset[5], label="", strokewidth=0) 
        end

        data, _, _ = integrate_model(ops, [x0, 0.0, z0], ti, tf, dt, type, dim)
        ϵf = norm(data[:,end], 2)
        if ϵf <= δ
            scatter!(ax12, x0, z0, color=colorset[5], label="", strokewidth=0) 
        end

        data, _, _ = integrate_model(ops, [0.0, y0, z0], ti, tf, dt, type, dim)
        ϵf = norm(data[:,end], 2)
        if ϵf <= δ
            scatter!(ax13, y0, z0, color=colorset[5], label="", strokewidth=0) 
        end
    end

    # Plot the ellipses
    u = range(0, 2π, length=100)
    rho = (θ) -> sqrt.(c_star ./ (P[1,1]*cos.(θ).^2 + 2*P[1,2]*cos.(θ).*sin.(θ) + P[2,2]*sin.(θ).^2))
    xs = (θ) -> rho(θ) .* cos.(θ)
    ys = (θ) -> rho(θ) .* sin.(θ)
    lines!(ax11, xs(u), ys(u), color=:black, linestyle=:solid, linewidth=6, label="")

    u = range(0, 2π, length=100)
    rho = (θ) -> sqrt.(c_star ./ (P[1,1]*cos.(θ).^2 + 2*P[1,3]*cos.(θ).*sin.(θ) + P[3,3]*sin.(θ).^2))
    xs = (θ) -> rho(θ) .* cos.(θ)
    zs = (θ) -> rho(θ) .* sin.(θ)
    lines!(ax12, xs(u), zs(u), color=:black, linestyle=:solid, linewidth=6, label="")

    u = range(0, 2π, length=100)
    rho = (θ) -> sqrt.(c_star ./ (P[2,2]*cos.(θ).^2 + 2*P[2,3]*cos.(θ).*sin.(θ) + P[3,3]*sin.(θ).^2))
    ys = (θ) -> rho(θ) .* cos.(θ)
    zs = (θ) -> rho(θ) .* sin.(θ)
    lines!(ax13, ys(u), zs(u), color=:black, linestyle=:solid, linewidth=6, label="")

    # Vector field of state trajectories
    if !isnothing(f)
        f1(x) = Point2f(f[1](x))
        f2(x) = Point2f(f[2](x))
        f3(x) = Point2f(f[3](x))

        streamplot!(ax11, f1, xi..xf, yi..yf, arrow_size=10, colormap=:gray1, alpha=0.4, gridsize=(32,32,32))
        streamplot!(ax12, f2, xi..xf, zi..zf, arrow_size=10, colormap=:gray1, alpha=0.4, gridsize=(32,32,32))
        streamplot!(ax13, f3, yi..yf, zi..zf, arrow_size=10, colormap=:gray1, alpha=0.4, gridsize=(32,32,32))
    end

    # Legend 
    elem1 = LineElement(color=:black, linestyle=:solid, linewidth=8)
    elem2 = PolyElement(color=colorset[5], strokecolor=:transparent)
    labels = [
        L"estimated domain of attraction$$", 
        L"true domain of attraction$$", 
    ]
    Legend(fig[4,1:3], 
        [elem1, elem2],
        labels, orientation=:horizontal,
        rowgap=10, labelsize=31, groupgap=60, 
        colgap=40, patchsize=(60,35), labelhalign=:left, 
        # padding=(10.0f0, 10.0f0, 10.0f0, 10.0f0),
        framevisible=false, 
    )
    supertitle = Label(fig[0, :], ax2title, fontsize=38)
    return fig
end


function plot_3d_crosssections2(c_star, ρ_int, P, Vdot, xrange, yrange, zrange, integration_params, max_iter;
                                meshsize=1e-2, ax2title="Domain of Attraction Estimate", dims="Q", dim=3, δ=0.1,
                                f=nothing, views=[[],[],[]], cmap=:buda)
    # Initialize the plot
    fig = Figure(size=(1000,700))

    # Colorset
    colorset = Makie.categorical_colors(:tol_light,9)

    # Cross-sections of each 2D plane
    ax11 = Axis(fig[1:3,1],
        xlabel=L"x_1", ylabel=L"x_2",
        xlabelsize=30, ylabelsize=30,
        limits=(xrange..., yrange...),
        aspect=DataAspect()
    )
    ax12 = Axis(fig[1:3,2],
        xlabel=L"x_1", ylabel=L"x_3",
        xlabelsize=30, ylabelsize=30,
        limits=(xrange..., zrange...),
        aspect=DataAspect()
    )
    ax13 = Axis(fig[1:3,3],
        xlabel=L"x_2", ylabel=L"x_3",
        xlabelsize=30, ylabelsize=30,
        limits=(yrange..., zrange...),
        aspect=DataAspect()
    )

    #####################
    # Details of 3D plot 
    #####################
    xi, xf = xrange[1], xrange[2]
    yi, yf = yrange[1], yrange[2]
    zi, zf = zrange[1], zrange[2]
    xpoints = xi:meshsize:xf
    ypoints = yi:meshsize:yf
    zpoints = zi:meshsize:zf

    # Plot the Lyapunov function ellipse
    Λ, V = eigen(P)
    a = sqrt(c_star/Λ[1])
    b = sqrt(c_star/Λ[2])
    c = sqrt(c_star/Λ[3])
    M(u,v) = [a*cos(u)*sin(v), b*sin(u)*sin(v), c*cos(v)]  # ellipsoid
    RM(u,v) = V * M(u,v)  # rotated ellipsoid
    u, v = range(0, 2π, length=20), range(0, π, length=20)
    xs, ys, zs = [[p[i] for p in RM.(u, v')] for i in 1:3]

    ####################
    # 2D cross-sections 
    ####################
    ops, ti, tf, dt, type = integration_params
    for _ in 1:max_iter
        lb, ub = xrange
        x0 = (ub .- lb) .* rand() .+ lb
        lb, ub = yrange
        y0 = (ub .- lb) .* rand() .+ lb
        lb, ub = zrange
        z0 = (ub .- lb) .* rand() .+ lb

        # Plot the 2D samples
        data, _, _ = integrate_model(ops, [x0, y0, 0.0], ti, tf, dt, type, dim)
        ϵf = norm(data[:,end], 2)
        if ϵf <= δ
            scatter!(ax11, x0, y0, color=colorset[5], label="", strokewidth=0) 
        end

        data, _, _ = integrate_model(ops, [x0, 0.0, z0], ti, tf, dt, type, dim)
        ϵf = norm(data[:,end], 2)
        if ϵf <= δ
            scatter!(ax12, x0, z0, color=colorset[5], label="", strokewidth=0) 
        end

        data, _, _ = integrate_model(ops, [0.0, y0, z0], ti, tf, dt, type, dim)
        ϵf = norm(data[:,end], 2)
        if ϵf <= δ
            scatter!(ax13, y0, z0, color=colorset[5], label="", strokewidth=0) 
        end
    end

    # Plot the ellipses
    u = range(0, 2π, length=100)
    rho = (θ) -> sqrt.(c_star ./ (P[1,1]*cos.(θ).^2 + 2*P[1,2]*cos.(θ).*sin.(θ) + P[2,2]*sin.(θ).^2))
    xs = (θ) -> rho(θ) .* cos.(θ)
    ys = (θ) -> rho(θ) .* sin.(θ)
    lines!(ax11, xs(u), ys(u), color=:black, linestyle=:solid, linewidth=6, label="")

    u = range(0, 2π, length=100)
    rho = (θ) -> sqrt.(c_star ./ (P[1,1]*cos.(θ).^2 + 2*P[1,3]*cos.(θ).*sin.(θ) + P[3,3]*sin.(θ).^2))
    xs = (θ) -> rho(θ) .* cos.(θ)
    zs = (θ) -> rho(θ) .* sin.(θ)
    lines!(ax12, xs(u), zs(u), color=:black, linestyle=:solid, linewidth=6, label="")

    u = range(0, 2π, length=100)
    rho = (θ) -> sqrt.(c_star ./ (P[2,2]*cos.(θ).^2 + 2*P[2,3]*cos.(θ).*sin.(θ) + P[3,3]*sin.(θ).^2))
    ys = (θ) -> rho(θ) .* cos.(θ)
    zs = (θ) -> rho(θ) .* sin.(θ)
    lines!(ax13, ys(u), zs(u), color=:black, linestyle=:solid, linewidth=6, label="")

    # Vector field of state trajectories
    if !isnothing(f)
        f1(x) = Point2f(f[1](x))
        f2(x) = Point2f(f[2](x))
        f3(x) = Point2f(f[3](x))

        streamplot!(ax11, f1, xi..xf, yi..yf, arrow_size=10, colormap=:gray1, alpha=0.4, gridsize=(32,32,32))
        streamplot!(ax12, f2, xi..xf, zi..zf, arrow_size=10, colormap=:gray1, alpha=0.4, gridsize=(32,32,32))
        streamplot!(ax13, f3, yi..yf, zi..zf, arrow_size=10, colormap=:gray1, alpha=0.4, gridsize=(32,32,32))
    end

    # Legend 
    elem1 = LineElement(color=:black, linestyle=:solid, linewidth=8)
    elem2 = PolyElement(color=colorset[5], strokecolor=:transparent)
    elem3 = PolyElement(color=Makie.resample_cmap(cmap, 5)[end], strokecolor=:transparent)
    labels = [
        L"estimated DoA$$", 
        L"true DoA$$", 
        L"$\frac{d\tilde{V}}{dt}>0$ region"
    ]
    Legend(fig[4,1:3], 
        [elem1, elem2, elem3],
        labels, orientation=:horizontal,
        rowgap=10, labelsize=35, groupgap=60, 
        colgap=40, patchsize=(60,35), labelhalign=:left, 
        # padding=(10.0f0, 10.0f0, 10.0f0, 10.0f0),
        framevisible=false, 
    )

    # 3D plots
    ax21 = Axis3(fig[5:7,1],
        # title=ax2title, titlesize=32, titlegap=0.0,
        # xlabel=L"x_1", ylabel=L"x_2", zlabel=L"x_3",
        # xlabelsize=30, ylabelsize=30, zlabelsize=30,
        limits=(xrange..., yrange..., zrange...),
        perspectiveness=views[1][1], azimuth=views[1][2], elevation=views[1][3], 
        aspect=(1,1,1)
    )
    ax22 = Axis3(fig[5:7,2],
        # title=ax2title, titlesize=32, titlegap=0.0,
        # xlabel=L"x_1", ylabel=L"x_2", zlabel=L"x_3",
        # xlabelsize=30, ylabelsize=30, zlabelsize=30,
        limits=(xrange..., yrange..., zrange...),
        perspectiveness=views[2][1], azimuth=views[2][2], elevation=views[2][3], 
        aspect=(1,1,1)
    )
    ax23 = Axis3(fig[5:7,3],
        # title=ax2title, titlesize=32, titlegap=0.0,
        # xlabel=L"x_1", ylabel=L"x_2", zlabel=L"x_3",
        # xlabelsize=30, ylabelsize=30, zlabelsize=30,
        limits=(xrange..., yrange..., zrange...),
        perspectiveness=views[3][1], azimuth=views[3][2], elevation=views[3][3], 
        aspect=(1,1,1)
    )

    # Heatmap to show area where Vdot > 0
    data = [Vdot([x,y,z]) for x=xpoints, y=ypoints, z=zpoints]
    data = data .* (data .>= 0)

    # Plot the Lyapunov function ellipse
    u, v = range(0, 2π, length=20), range(0, π, length=20)
    xs, ys, zs = [[p[i] for p in RM.(u, v')] for i in 1:3]
    for ax in [ax21, ax22, ax23]
        volume!(ax, xpoints, ypoints, zpoints, data, 
            algorithm=:iso, isorange=0.5, colormap=cmap,
            colorrange=(0.0,0.1)
        )
        wireframe!(ax, 
            xs, ys, zs, color=:black
        )
        hidedecorations!(ax)
    end

    return fig
end


function plot_all_subsystems(N, P, fs, c_star, integration_params, xrange, yrange; 
                             num_of_cols=5, sample_width=0.1, rr=0.1, mz=10)
    with_theme(theme_latexfonts()) do
        fig = Figure(size=(1000,400))

        # Colorset
        colorset = Makie.categorical_colors(:tol_light,9)

        for i in 1:N
            ax = Axis(
                fig[((i-1)÷num_of_cols)+1, ((i-1)%num_of_cols)+1],
                aspect=DataAspect(),
                # limits=(xrange..., yrange...)
            )
            
            f = fs[i]
            ti, tf, dt, type = integration_params
            tmp_points = [[xi, yi] for xi in xrange[1]:sample_width:xrange[2], yi in yrange[1]:sample_width:yrange[2]]
            for x0 in tmp_points
                data, _, _ = integrate_model(f, x0, ti, tf, dt, type, 2)
                # Plot the sample if it is within the true DoA
                if norm(data[:,end], 2) <= rr
                    scatter!(ax, data[1,1], data[2,1], color=colorset[5], label="", strokewidth=0, alpha=0.7, markersize=mz)
                end
            end

            # Plot the Lyapunov function ellipse
            α = range(0, 2π, length=1000)
            Λ, V = eigen(P[2i-1:2i,2i-1:2i])
            a = sqrt(c_star/Λ[1])
            b = sqrt(c_star/Λ[2])
            M(u) = [a*cos(u), b*sin(u)]    # ellipse
            RM(u) = V * M.(u)      # rotated ellipsoid
            xyα = reduce(hcat, RM.(α))
            lines!(ax, xyα[1,:], xyα[2,:], label="", color=:black, linewidth=5)

            # Hide spine and decorations
            hidedecorations!(ax)
            hidespines!(ax)
        end
        ln = LineElement(color=:black, linewidth=5, linestyle=:solid)
        bd = PolyElement(color=(colorset[5],0.7), strokecolor=:transparent, strokewidth=1)
        elements = [ln, bd]
        labels = [L"estimated domain of attraction$$", L"true domain of attraction$$"]
        Legend(
            fig[end+1,:], elements, labels, orientation=:horizontal, rowgap=10, labelsize=31, 
            groupgap=60, colgap=40, patchsize=(60,35), labelhalign=:left, framevisible=false
        )
        return fig
    end
end