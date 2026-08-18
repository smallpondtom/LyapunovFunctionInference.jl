export LyapInfOptions

"""
    Options for Lyapunov Function Inference (LyapInf)

# Fields
- `α::Real = 1e-4`: Eigenvalue shift parameter for P (enforces P ⪰ αI)
- `β::Real = 1e-4`: Eigenvalue shift parameter for Q (enforces Q ⪰ βI)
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
- `assume_nonorthogonal::Bool = false`: Assume non-orthogonal x^T in the optimization (quadratic ansatz only)
- `polynomial_order::Int = 2`: Even degree 2ν of the SOS Lyapunov function ansatz
  V(s) = z(s)'Pz(s) with z(s) = [s; s^{⊘2}; …; s^{⊘ν}], e.g., 2 for quadratic,
  4 for quartic, 6 for sextic.

# Notes
- `polynomial_order` must be a positive even integer. `polynomial_order = 2`
  recovers the standard quadratic ansatz V(s) = s'Ps.
- Optimize P and Q options are: P, joint, and alternate.
- Optimizer options are: Ipopt and SCS.
- SCS does not support optimizing P and Q together ("joint"), and "joint"
  currently supports only `polynomial_order = 2`.

# Example
```julia
options = LyapInfOptions(
    α=1e-4,
    β=1e-4,
    δS=1e-5,
    δJ=1e-3,
    max_iter=100000,
    opt_max_iter=100,
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="none",
    verbose=false,
    optimize_PandQ="P",
    HSL_lib_path="none",
    polynomial_order=4,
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
    is_quad::Bool               = true     # (legacy, unused by the SOS formulation) If the system is quadratic
    is_cubic::Bool              = false    # (legacy, unused by the SOS formulation) If the system is cubic
    assume_nonorthogonal::Bool  = false    # Assume non-orthogonal x^T in the optimization
    polynomial_order::Int       = 2        # Even degree 2ν of the SOS Lyapunov function

    @assert (polynomial_order > 0 && iseven(polynomial_order)) "The polynomial order of the SOS Lyapunov ansatz must be a positive even integer (2, 4, 6, ...)."
    @assert (optimize_PandQ in ["P", "joint", "alternate"]) "Optimize P and Q options are: P, joint, and alternate."
    @assert (optimizer in ["ipopt", "Ipopt", "SCS"]) "Optimizer options are: Ipopt and SCS."
    @assert !(optimizer == "SCS" && optimize_PandQ == "joint") "SCS does not support optimizing P and Q together."
    @assert !(optimize_PandQ == "joint" && polynomial_order != 2) "Joint optimization of P and Q only supports the quadratic (degree-2) ansatz."
    @assert !(assume_nonorthogonal && polynomial_order != 2) "The nonorthogonal formulation only supports the quadratic (degree-2) ansatz."
end
