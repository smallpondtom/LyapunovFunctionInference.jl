export LyapInfOptions

""" 
    Options for Intrusive Lyapunov Function Inference (LyapInf)

# Fields
- `α::Real = 1e-4`: Eigenvalue shift parameter for P
- `β::Real = 1e-4`: Eigenvalue shift parameter for Q
- `δS::Real = 1e-5`: Symmetricity tolerance for P
- `δJ::Real = 1e-3`: Gradient of objective value tolerance for the optimization
- `max_iter::Int = 100000`: Maximum number of iterations for the optimization
- `opt_max_iter::Int = 100`: Maximum number of iterations for the solving for both P and Q in loop
- `extra_iter::Int = 3`: Number of extra iterations to run after the optimization has converged
- `optimizer::String = "SCS"`: Optimizer to use for the optimization
- `ipopt_linear_solver::String = "none"`: Linear solver for Ipopt
- `verbose::Bool = false`: Enable verbose output for the optimization
- `optimize_PandQ::String = "P"`: Optimize both P and Q
- `HSL_lib_path::String = "none"`: Path to the HSL library
- `is_quad::Bool = true`: If the system is quadratic
- `is_cubic::Bool = false`: If the system is cubic
- `assume_nonorthogonal::Bool = false`: Assume non-orthogonal x^T in the optimization
- `polynomial_order::Int = 2`: Polynomial order of the Lyapunov function

# Notes
- The system must be either quadratic, cubic, or both.
- Optimize P and Q options are: P, both, and together.
- Optimizer options are: Ipopt and SCS.
- SCS does not support optimizing P and Q together.

# Example
```julia
options = LyapInfOptions(
    α=1e-4,
    β=1e-4,
    δS=1e-5,
    δ∇J=1e-3,
    max_iter=100000,
    opt_max_iter=100,
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="none",
    verbose=false,
    optimize_PandQ="P",
    HSL_lib_path="none",
    is_quad=true,
    is_cubic=false
)
```
"""
@with_kw mutable struct LyapInfOptions 
    α::Real                     = 1e-4     # Eigenvalue shift parameter for P
    β::Real                     = 1e-4     # Eigenvalue shift parameter for Q
    δS::Real                    = 1e-5     # Symmetricity tolerance for P
    δJ::Real                    = 1e-3     # gradient of Objective value tolerance for the optimization
    max_iter::Int               = 100000   # Maximum number of iterations for the optimization
    opt_max_iter::Int           = 100      # Maximum number of iterations for the solving for both P and Q in loop
    extra_iter::Int             = 3        # Number of extra iterations to run after the optimization has converged
    optimizer::String           = "SCS"    # Optimizer to use for the optimization
    ipopt_linear_solver::String = "none"   # Linear solver for Ipopt
    verbose::Bool               = false    # Enable verbose output for the optimization
    optimize_PandQ::String      = "P"      # Optimize both P and Q 
    HSL_lib_path::String        = "none"   # Path to the HSL library
    is_quad::Bool               = true     # If the system is quadratic
    is_cubic::Bool              = false    # If the system is cubic
    assume_nonorthogonal::Bool  = false    # Assume non-orthogonal x^T in the optimization
    polynomial_order::Int       = 2        # Polynomial order of the Lyapunov function

    @assert (is_quad || is_cubic) "The system must be either quadratic, cubic, or both."
    @assert (optimize_PandQ in ["P", "joint", "alternate"]) "Optimize P and Q options are: P, joint, and alternate."
    @assert (optimizer in ["ipopt", "Ipopt", "SCS"]) "Optimizer options are: Ipopt and SCS."
    @assert !(optimizer == "SCS" && optimize_PandQ == "joint") "SCS does not support optimizing P and Q together."
end


