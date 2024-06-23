export skp_levelsurface


"""
    skp_levelsurface(P::AbstractArray{T}, Ahat::AbstractArray{T}, Hhat::AbstractArray{T}=[], 
                     Ghat::AbstractArray{T}=[]; dims::Tuple=(1,2)) where T<:Real

Estimate the stability radius of the system using the inferred Lyapunov function P by
Sawant, Kramer, and Peherstorfer (SKP).

# Arguments
* `P::AbstractArray{T}`: inferred quadratic Lyapunov function matrix
* `Ahat::AbstractArray{T}`: system operator
* `Hhat::AbstractArray{T}`: quadratic operator
* `Ghat::AbstractArray{T}`: cubic operator
* `dims::Tuple`: dimensions of the system (1,2) for quadratic, (1,3) for cubic, and (1,2,3) or (2,3) for quadratic-cubic systems

# Returns
* `ρ::Float64`: estimated SKP stability radius
* `c::Float64`: estimated SKP level surface 

# References
N. Sawant, B. Kramer, and B. Peherstorfer, “Physics-informed regularization and structure preservation
for learning stable reduced models from data with operator inference,” Computer Methods in Applied 
Mechanics and Engineering, vol. 404, p. 115836, Feb. 2023, doi: 10.1016/j.cma.2022.115836.
"""
function skp_levelsurface(P::AbstractArray{T}, Ahat::AbstractArray{T}, Hhat::AbstractArray{T}=T[],
                   Ghat::AbstractArray{T}=T[]; dims::Tuple=(1,2)) where T<:Real
    if (2 in dims) && (3 in dims)
        @assert !isempty(Hhat) && !isempty(Ghat) "Hhat and Ghat must be provided for quadratic-cubic system."
        Q = -(Ahat' * P + P * Ahat)
        U = cholesky(Q).U
        σmin = minimum(svd(U).S)

        part1 = sqrt(norm(P,2) * norm(Hhat,2) + 2*σmin^2 * norm(Ghat,2)) / 2 / norm(Ghat,2)
        part2 = sqrt(norm(P,2)) * norm(Hhat,2) / 2 / norm(Ghat,2)
        c = part1 - part2 
    elseif (2 in dims) && !(3 in dims)
        @assert !isempty(Hhat) "Hhat must be provided for quadratic system."
        Q = -(Ahat' * P + P * Ahat)
        U = cholesky(Q).U
        σmin = minimum(svd(U).S)
        c = σmin^2 / sqrt(norm(P,2)) / norm(Hhat,2) / 2
    elseif !(2 in dims) && (3 in dims)
        @assert !isempty(Ghat) "Ghat must be provided for cubic system."
        Q = -(Ahat' * P + P * Ahat)
        U = cholesky(Q).U
        σmin = minimum(svd(U).S)
        c = σmin / sqrt(2 * norm(Ghat,2))
    else
        error("Invalid dimensions. Support only for quadratic and cubic systems.")
    end
    ρ = c / (sqrt ∘ eigmax)(P)  # in [SKP] definition c = c^2 (which is a little confusing)
    return ρ, c
end