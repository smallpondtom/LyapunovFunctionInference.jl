export skp_levelsurface


"""
    skp_levelsurface(P::AbstractArray{T}, A::AbstractArray{T}, H::AbstractArray{T}=[], 
                     G::AbstractArray{T}=[]; dims::Tuple=(1,2)) where T<:Real

Estimate the stability radius of the system using the inferred Lyapunov function P by
Sawant, Kramer, and Peherstorfer (SKP).

# Arguments
* `P::AbstractArray{T}`: inferred quadratic Lyapunov function matrix
* `A::AbstractArray{T}`: system operator
* `A2::AbstractArray{T}`: quadratic operator
* `A3::AbstractArray{T}`: cubic operator
* `dims::Tuple`: dimensions of the system (1,2) for quadratic, (1,3) for cubic, and (1,2,3) or (2,3) for quadratic-cubic systems

# Returns
* `ρ::Float64`: estimated SKP stability radius
* `c::Float64`: estimated SKP level surface 

# References
N. Sawant, B. Kramer, and B. Peherstorfer, “Physics-informed regularization and structure preservation
for learning stable reduced models from data with operator inference,” Computer Methods in Applied 
Mechanics and Engineering, vol. 404, p. 115836, Feb. 2023, doi: 10.1016/j.cma.2022.115836.
"""
function skp_levelsurface(P::AbstractArray{T}, A::AbstractArray{T}; A2::AbstractArray{T}=T[],
                   A3::AbstractArray{T}=T[], dims::Tuple=(1,2), tol::Real=1e-15) where T<:Real
    Q = -(A' * P + P * A)
    if all(isapprox.(Q - Q', 0; atol=tol))
        Q = (Q + Q') / 2  # ensure Q is symmetric if below tolerance
        U = cholesky(Q).U
    else
        error("Q is not symmetric.")
    end

    if (2 in dims) && (3 in dims)
        @assert !isempty(A2) && !isempty(A3) "A2 and A3 must be provided for quadratic-cubic system."
        σmin = minimum(svd(U).S)
        part1 = sqrt(norm(P,2) * norm(A2,2) + 2*σmin^2 * norm(A3,2)) / 2 / norm(A3,2)
        part2 = sqrt(norm(P,2)) * norm(A2,2) / 2 / norm(A3,2)
        c = part1 - part2 
    elseif (2 in dims) && !(3 in dims)
        @assert !isempty(A2) "A2 must be provided for quadratic system."
        σmin = minimum(svd(U).S)
        c = σmin^2 / sqrt(norm(P,2)) / norm(A2,2) / 2
    elseif !(2 in dims) && (3 in dims)
        @assert !isempty(A3) "A3 must be provided for cubic system."
        σmin = minimum(svd(U).S)
        c = σmin / sqrt(2 * norm(A3,2))
    else
        error("Invalid dimensions. Support only for quadratic and cubic systems.")
    end
    ρ = c / (sqrt ∘ eigmax)(P)  # in [SKP] definition c = c^2 (which is a little confusing)
    return ρ, c
end