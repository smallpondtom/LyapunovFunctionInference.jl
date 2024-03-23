"""
A function to sample from a special kind of Gaussian random field.
"""

@with_kw struct KLGRF
    τ::Float64
    α::Float64
    BC::String
end


"""
Generate a Karhunen-Loève Gaussian random field.
"""
function KLGRF(τ::Float64=1.0, α::Float64=1.0, BC::String="periodic")
    # 'P': Periodic
    # 'HD': Homogeneous Dirichlet
    # 'HN': Homogeneous Neumann
    @assert BC in ["P", "HD", "HN"] "Boundary condition must be one of 'P', 'HD', or 'HN'."
    return KLGRF(τ, α, BC, sample)
end

function compute_eigenvalues(i::Int, τ::Float64, α::Float64, L::Real, BC::String)::Float64
    if BC == "P"
        λi2 = τ^(2*α-1) * (4 * i^2 * π^2 / L^2 + τ^2)^(-α)
    elseif BC == "HD" || BC == "HN"
        λi2 = τ^(2*α-1) * (i^2 * π^2 / L^2 + τ^2)^(-α)
    else
        error("Boundary condition must be one of 'P', 'HD', or 'HN'.")
    end
    return sqrt(λi2)
end

function compute_eigenvalues(i::Array{<:Int}, τ::Float64, α::Float64, L::Real, BC::String)::Array{Float64}
    return [compute_eigenvalues(index, τ, α, L, BC) for index in i]
end

function compute_eigenvectors(x::Array{<:Real}, i::Int, L::Real, BC::String)::Float64
    if BC == "P"
        return sqrt(2/L) * sin.(2 * i * π * x / L) + sqrt(2/L) * cos.(2 * i * π * x / L)
    elseif BC == "HD"
        return sqrt(2/L) * sin(i * π * x / L)
    elseif BC == "HN"
        return sqrt(2/L) * cos(i * π * x / L)
    else
        error("Boundary condition must be one of 'P', 'HD', or 'HN'.")
    end
end


function gen_eigenvalue(τ::Float64, α::Float64, L::Real, BC::String)::Function
    if BC == "P"
        λi(i::Int)::Float64 = sqrt(τ^(2*α-1) * (4 * i^2 * π^2 / L^2 + τ^2)^(-α))
    elseif BC == "HD" || BC == "HN"
        λi(i::Int)::Float64 = sqrt(τ^(2*α-1) * (i^2 * π^2 / L^2 + τ^2)^(-α))
    else
        error("Boundary condition must be one of 'P', 'HD', or 'HN'.")
    end
    return λi
end


function gen_eigenvectors(x::Array{<:Real}, L::Real, BC::String)
    if BC == "P"
        ϕ2im1(i::Int)::Array{<:Real} = sqrt(2/L) * sin.(2 * i * π * x / L) 
        ϕ2i(i::Int)::Array{<:Real} = sqrt(2/L) * cos.(2 * i * π * x / L)
        return ϕ2im1, ϕ2i
    elseif BC == "HD"
        ϕi(i::Int)::Array{<:Real} = sqrt(2/L) * sin(i * π * x / L)
        return ϕi
    elseif BC == "HN"
        ϕi(i::Int)::Array{<:Real} = sqrt(2/L) * cos(i * π * x / L)
        return ϕi
    else
        error("Boundary condition must be one of 'P', 'HD', or 'HN'.")
    end
end

# function compute_eigenvectors(x::Array{<:Real}, i::Int, L::Real, BC::String)::Float64
#     if BC == "P"
#         return sqrt(2/L) * sin.(2 * i * π * x / L), sqrt(2/L) * cos.(2 * i * π * x / L)
#     elseif BC == "HD"
#         return sqrt(2/L) * sin(i * π * x / L)
#     elseif BC == "HN"
#         return sqrt(2/L) * cos(i * π * x / L)
#     else
#         error("Boundary condition must be one of 'P', 'HD', or 'HN'.")
#     end
# end

function compute_eigenvectors(x::Array{<:Real}, i::Array{<:Int}, L::Real, BC::String)::Array{Float64}
    all_eigvecs = [compute_eigenvectors(x, index, L, BC) for index in i]
    return reduce(hcat, all_eigvecs)
end


function compute_eigenvectors(x::Array{<:Real}, i::Array{<:Int}, L::Real, BC::String)::Array{Float64}
    all_eigvecs = [compute_eigenvectors(x, index, L, BC) for index in i]
    return reduce(hcat, all_eigvecs)
end

function (grf::KLGRF)(x::Array{<:Real}, N::Int, L::Real)::Array{Float64}
    if grf.BC == "P"
        λi = gen_eigenvalue(grf.τ, grf.α, L, grf.BC)
        ϕ2im1, ϕ2i = gen_eigenvectors(x, L, grf.BC)
        u(i::Int)::Array{Float64} = randn() * λi(i) * ϕ2im1(i) + randn() * λi(i) * ϕ2i(i)
        return sum(u.(1:N), dims=2)
    elseif grf.BC == "HD" || grf.BC == "HN"
        λi = gen_eigenvalue(grf.τ, grf.α, L, grf.BC)
        ϕi = gen_eigenvectors(x, L, grf.BC)
        u(i::Int)::Array{Float64} = randn() * λi(i) * ϕi(i)
        return sum(u.(1:N), dims=2)
    else
        error("Boundary condition must be one of 'P', 'HD', or 'HN'.")
    end
end