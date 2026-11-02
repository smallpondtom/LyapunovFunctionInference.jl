include("skp_levelsurface.jl")
include("sampling.jl")
include("optimize.jl")
include("certificate.jl")
include("ray_sampling.jl")

export minmax_ellipsoid_radius
export sample_maxlevelsurface
export opt_maxlevelsurface


"""
    minmax_ellipsoid_radius(P::AbstractArray{T}) where T

Compute the domain of attraction using inferred quadratic Lyapunov function 
matrix P.

# Arguments
* `P::AbstractArray{T}`: quadratic Lyapunov function matrix

# Returns
* `rmin::Float64`: minimum radius of the P matrix (ellipsoid)
* `rmax::Float64`: maximum radius of the P matrix (ellipsoid)
"""
function minmax_ellipsoid_radius(P::AbstractArray{T}) where T
    λmin = (abs ∘ eigmin)(P) 
    λmax = (abs ∘ eigmax)(P)
    rmax = 1 / sqrt(λmin)
    rmin = 1 / sqrt(λmax)
    return rmin, rmax
end