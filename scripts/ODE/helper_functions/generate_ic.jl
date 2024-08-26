function radial_ic(rad::Real, number_of_ic::Int; dim=2)
    if dim == 2
        θ = range(0, stop=2π*(1-1/number_of_ic), length=number_of_ic)
        return [rad * [cos(θ[i]), sin(θ[i])] for i in 1:number_of_ic], number_of_ic
    else
        ϕ = range(0, stop=π, length=number_of_ic)
        θ = range(0, stop=2π*(1-1/number_of_ic), length=number_of_ic)
        angles = vec(collect(Iterators.product(ϕ, θ)))
        ics = [rad * [sin(ϕ)*cos(θ), sin(ϕ)*sin(θ), cos(ϕ)] for (ϕ, θ) in angles]
        return ics, length(ics)
    end
end

function square_ic(side_length::Real, number_of_ic::Int; 
                   length_range::Tuple{<:Real,<:Real}=(side_length,side_length),
                   length_step::Real=0.5)
    r = side_length / 2
    ics = [[r, -r], [-r, r], [r, r], [-r, -r]]
    for rr in length_range[1]:length_step:length_range[2]
        # Generate data on the straightened perimeter of the square
        δ = 8*rr / number_of_ic
        zi = 0:δ:(8*rr-δ)

        # Generate the x-data on the perimeter of the square
        xi = (-rr .+ zi).*(0 .<= zi .< 2*rr) 
        xi .+= rr * (2*rr .<= zi .< 4*rr) 
        xi .+= (rr + 4*rr .- zi) .* (4*rr .<= zi .< 6*rr) 
        xi .-= rr * (6*rr .<= zi .<= 8*rr)

        # Generate the y-data on the perimeter of the square
        yi = rr * (0 .<= zi .< 2*rr) 
        yi .+= (rr .- zi .+ 2*rr) .* (2*rr .<= zi .< 4*rr) 
        yi .-= rr * (4*rr .<= zi .< 6*rr) 
        yi .+= (-rr - 6*rr .+ zi) .* (6*rr .<= zi .<= 8*rr)

        for i in eachindex(xi)
            push!(ics, [xi[i], yi[i]])
        end
    end
    return ics, length(ics)
end