export skp_levelsurface

"""
    skp_levelsurface(P::AbstractArray{T}, A::AbstractArray{T}; A2::AbstractArray{T}=T[],
                     A3::AbstractArray{T}=T[], dims::Tuple=(1,2), published::Bool=false,
                     tol::Real=1e-12) where T<:Real

Estimate a level set ``\\{x : x^\\top P x < c\\}`` on which ``\\dot V < 0`` for the quadratic
Lyapunov function ``V(x) = x^\\top P x``, following the norm-bound approach of
Sawant, Kramer, and Peherstorfer (SKP) [SawantPRS2023](@citet).

With `published=false` (default), the level is certified: ``\\dot V < 0`` holds on the
entire sublevel set. The quadratic bound coincides with SKP Eq. (16) (with spectral norms).
The cubic and quadratic-cubic bounds correct SKP Eqs. (18) and (20), which can overstate the
level by a factor of ``\\sqrt{\\|P\\|/\\lambda_{\\min}(P)}``.

With `published=true`, the formulas of SKP Eqs. (16), (18), (20) are reproduced as stated
(Frobenius norms), for comparison against the paper.

# Arguments
* `P::AbstractArray{T}`: quadratic Lyapunov function matrix (symmetric positive definite)
* `A::AbstractArray{T}`: linear operator
* `A2::AbstractArray{T}`: quadratic operator acting on ``x \\otimes x`` (n × n²)
* `A3::AbstractArray{T}`: cubic operator acting on ``x \\otimes x \\otimes x`` (n × n³)
* `dims::Tuple`: (1,2) quadratic, (1,3) cubic, (1,2,3) or (2,3) quadratic-cubic
* `published::Bool`: reproduce the SKP formulas as published instead of the certified/corrected bound
* `tol::Real`: tolerance for the symmetry check of `P`

# Returns
* `ρ::Float64`: radius of the largest Euclidean ball inside the level set, ``\\sqrt{c/\\lambda_{\\max}(P)}``
* `c::Float64`: level value, so the region is ``\\{x : x^\\top P x < c\\}`` (SKP's ``\\hat\\rho^2``)

# Reference
* N. Sawant, B. Kramer, and B. Peherstorfer, “Physics-informed regularization
  and structure preservation for learning stable reduced models from data with
  operator inference,” Computer Methods in Applied Mechanics and Engineering,
  vol. 404, p. 115836, Feb. 2023, doi: 10.1016/j.cma.2022.115836.
"""
function skp_levelsurface(P::AbstractArray{T}, A::AbstractArray{T}; A2::AbstractArray{T}=T[],
                          A3::AbstractArray{T}=T[], dims::Tuple=(1,2), published::Bool=false,
                          tol::Real=1e-12) where T<:Real
    @assert isapprox(P, P'; atol=tol) "P is not symmetric."
    Ps = Symmetric((P + P') / 2)
    λminP, λmaxP = eigmin(Ps), eigmax(Ps)
    @assert λminP > 0 "P is not positive definite."

    Q = Symmetric(-(A' * Ps + Ps * A))
    σ2 = eigmin(Q)                       # σ_min(L)^2 with L L' = Q
    @assert σ2 > 0 "Q = -(A'P + PA) is not positive definite."

    # Spectral norms give the tightest certified bound; Frobenius reproduces SKP.
    mnorm = published ? (M -> norm(M)) : (M -> opnorm(M))
    p = mnorm(Ps)

    quad  = (2 in dims) && !(3 in dims)
    cubic = !(2 in dims) && (3 in dims)
    qc    = (2 in dims) && (3 in dims)

    if quad
        @assert !isempty(A2) "A2 must be provided for quadratic system."
        h = mnorm(A2)
        # √V < σ²/(2√p h); identical for published and certified
        c = σ2^2 / (4 * p * h^2)
    elseif cubic
        @assert !isempty(A3) "A3 must be provided for cubic system."
        k = mnorm(A3)
        c = published ? σ2 / (2k) :                       # SKP (18), not certified
                        σ2 * sqrt(λminP / p) / (2k)       # certified
    elseif qc
        @assert !isempty(A2) && !isempty(A3) "A2 and A3 must be provided for quadratic-cubic system."
        h, k = mnorm(A2), mnorm(A3)
        if published
            # SKP (20), not certified
            ρhat = (sqrt(p * h^2 + 2σ2 * k) - sqrt(p) * h) / (2k)
        else
            # certified: positive root of a s² + b s - σ² = 0 with s = √V
            a = 2 * sqrt(p) * k / sqrt(λminP)
            b = 2 * sqrt(p) * h
            ρhat = (-b + sqrt(b^2 + 4a * σ2)) / (2a)
        end
        c = ρhat^2
    else
        error("Invalid dimensions. Support only for quadratic and cubic systems.")
    end

    ρ = sqrt(c / λmaxP)
    return ρ, c
end

## Just keeping older version

# """
#     skp_levelsurface(P::AbstractArray{T}, A::AbstractArray{T}, H::AbstractArray{T}=[], 
#                      G::AbstractArray{T}=[]; dims::Tuple=(1,2)) where T<:Real

# Estimate the stability radius of the system using the inferred Lyapunov function P by
# Sawant, Kramer, and Peherstorfer (SKP) [SawantPRS2023](@citet).

# # Arguments
# * `P::AbstractArray{T}`: inferred quadratic Lyapunov function matrix
# * `A::AbstractArray{T}`: system operator
# * `A2::AbstractArray{T}`: quadratic operator
# * `A3::AbstractArray{T}`: cubic operator
# * `dims::Tuple`: dimensions of the system (1,2) for quadratic, (1,3) for cubic, and (1,2,3) or (2,3) for quadratic-cubic systems

# # Returns
# * `ρ::Float64`: estimated SKP stability radius
# * `c::Float64`: estimated SKP level surface 

# # Reference 
# * N. Sawant, B. Kramer, and B. Peherstorfer, “Physics-informed regularization
#   and structure preservation for learning stable reduced models from data with
#   operator inference,” Computer Methods in Applied Mechanics and Engineering,
#   vol. 404, p. 115836, Feb. 2023, doi: 10.1016/j.cma.2022.115836.
# """
# function skp_levelsurface(P::AbstractArray{T}, A::AbstractArray{T}; A2::AbstractArray{T}=T[],
#                    A3::AbstractArray{T}=T[], dims::Tuple=(1,2), tol::Real=1e-15) where T<:Real
#     Q = -(A' * P + P * A)
#     if all(isapprox.(Q - Q', 0; atol=tol))
#         Q = (Q + Q') / 2  # ensure Q is symmetric if below tolerance
#         U = cholesky(Q).U
#     else
#         error("Q is not symmetric.")
#     end

#     if (2 in dims) && (3 in dims)
#         @assert !isempty(A2) && !isempty(A3) "A2 and A3 must be provided for quadratic-cubic system."
#         σmin = minimum(svd(U).S)
#         part1 = sqrt(norm(P,2) * norm(A2,2) + 2*σmin^2 * norm(A3,2)) / 2 / norm(A3,2)
#         part2 = sqrt(norm(P,2)) * norm(A2,2) / 2 / norm(A3,2)
#         c = part1 - part2 
#     elseif (2 in dims) && !(3 in dims)
#         @assert !isempty(A2) "A2 must be provided for quadratic system."
#         σmin = minimum(svd(U).S)
#         c = σmin^2 / sqrt(norm(P,2)) / norm(A2,2) / 2
#     elseif !(2 in dims) && (3 in dims)
#         @assert !isempty(A3) "A3 must be provided for cubic system."
#         σmin = minimum(svd(U).S)
#         c = σmin / sqrt(2 * norm(A3,2))
#     else
#         error("Invalid dimensions. Support only for quadratic and cubic systems.")
#     end
#     ρ = c / (sqrt ∘ eigmax)(P)  # in [SKP] definition c = c^2 (which is a little confusing)
#     return ρ, c
# end