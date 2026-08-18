"""
    A function to sample from a special kind of Gaussian random field.
"""
mutable struct GRF
    τ::Real
    α::Real
    BC::String
end


"""
    Generate a Karhunen-Loève Gaussian random field.
"""
function KLGRF(; τ::Real=1.0, α::Real=1.0, BC::String="P")::GRF
    # 'P': Periodic
    # 'HD': Homogeneous Dirichlet
    # 'HN': Homogeneous Neumann
    @assert BC in ["P", "HD", "HN"] "Boundary condition must be one of 'P', 'HD', or 'HN'."
    return GRF(τ, α, BC)
end


"""
    Generate the eigenvalues of the covariance operator for the GRF based on the 
    specified boundary conditions.
"""
function gen_eigenvalues(τ::Real, α::Real, L::Real, BC::String)::Function
    if BC == "P"
        λi = (i) -> sqrt(τ^(2*α-1) * (4 * i^2 * π^2 / L^2 + τ^2)^(-α))
    elseif BC == "HD" || BC == "HN"
        λi = (i) -> sqrt(τ^(2*α-1) * (i^2 * π^2 / L^2 + τ^2)^(-α))
    else
        error("Boundary condition must be one of 'P', 'HD', or 'HN'.")
    end
    return λi
end


"""
    Generate the eigenvectors of the covariance operator for the GRF based on 
    the specified boundary conditions.
"""
function gen_eigenvectors(x::Array{<:Real}, L::Real, BC::String)
    if BC == "P"
        ϕ2im1 = (i) -> sqrt(2/L) * sin.(2 * i * π * x / L) 
        ϕ2i = (i) -> sqrt(2/L) * cos.(2 * i * π * x / L)
        return ϕ2im1, ϕ2i
    elseif BC == "HD"
        ϕi = (i) -> sqrt(2/L) * sin.(i * π * x / L)
        return ϕi
    elseif BC == "HN"
        ϕi = (i) -> sqrt(2/L) * cos.(i * π * x / L)
        return ϕi
    else
        error("Boundary condition must be one of 'P', 'HD', or 'HN'.")
    end
end


"""
    Sample from the GRF using the Karhunen-Loève expansion.
"""
function (grf::GRF)(x::Array{<:Real}, N::Int, L::Real, σ2::Real=1.0)::Array{Float64}
    σ = sqrt(σ2)
    if grf.BC == "P"
        λi = gen_eigenvalues(grf.τ, grf.α, L, grf.BC)
        ϕ2im1, ϕ2i = gen_eigenvectors(x, L, grf.BC)
        u = (i) -> σ*randn() * λi(i) * ϕ2im1(i) + σ*randn() * λi(i) * ϕ2i(i)
        return sum(u.(1:N))
    elseif grf.BC == "HD" || grf.BC == "HN"
        λi = gen_eigenvalues(grf.τ, grf.α, L, grf.BC)
        ϕi = gen_eigenvectors(x, L, grf.BC)
        u = (i) -> σ*randn() * λi(i) * ϕi(i)
        return sum(u.(1:N))
    else
        error("Boundary condition must be one of 'P', 'HD', or 'HN'.")
    end
end
