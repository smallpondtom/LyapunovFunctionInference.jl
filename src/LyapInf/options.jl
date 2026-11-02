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

## Manifold-optimization solver (`optimizer = "manopt"`)
Solves `min J(P)` subject to `α I ⪯ P ⪯ manopt_upper I` on the SPD manifold
with Manopt.jl (see `optimize_lyapunov_manopt`). The upper bound defaults to
`(1 - α)/ν`, which with unit-ball scaled data gives `α‖x‖² ≤ V(x) ≤ (1-α)‖x‖²`.
- `manopt_method::String = "barrier"`: `"barrier"` (log-barrier with
  continuation in τ) or `"parametrized"` (P = αI + (hi-α) X(I+X)⁻¹, X ≻ 0,
  single solve)
- `manopt_solver::String = "trust_regions"`: inner Manopt solver,
  `"trust_regions"`, `"conjugate_gradient"`, or `"gradient_descent"`
- `manopt_use_hessian::Bool = true`: supply the exact Riemannian Hessian to
  the trust-region solver (otherwise a finite-difference approximation)
- `manopt_upper::Union{Nothing,Real} = nothing`: upper eigenvalue bound of P;
  `nothing` means `(1 - α)/ν`
- `manopt_grad_tol::Real = 1e-8`: inner stopping tolerance on the Riemannian
  gradient norm
- `manopt_gap_tol::Real = 1e-8`: stopping tolerance on the Frank-Wolfe gap,
  an upper bound on `J(P) - J*`
- `manopt_max_iter::Int = 1000`: iteration cap of each inner solve (barrier)
  or of the whole solve (parametrized)
- `manopt_chunk::Int = 100`: iterations between Frank-Wolfe gap checks
  (parametrized method)
- `manopt_tr_radius::Union{Nothing,Real} = 1.0`: maximum trust-region radius
  (`nothing` uses the Manopt default)
- `manopt_init_margin::Real = 0.05`: the initial P has its eigenvalues clipped
  into `[lo + δ, hi - δ]`, `δ = manopt_init_margin (hi - lo)`
- `barrier_tau0::Real = 1e-2`, `barrier_tau_factor::Real = 10.0`,
  `barrier_tau_final::Real = 1e-8`: barrier continuation schedule
  τ = τ₀, τ₀/factor, … until τ ≤ τ_final (or the gap tolerance is met)

# Notes
- `polynomial_order` must be a positive even integer. `polynomial_order = 2`
  recovers the standard quadratic ansatz V(s) = s'Ps.
- Optimize P and Q options are: P, joint, and alternate.
- Optimizer options are: Ipopt, SCS, and manopt.
- SCS and manopt do not support optimizing P and Q together ("joint"), and
  "joint" currently supports only `polynomial_order = 2`.
- Only the manopt optimizer enforces the upper eigenvalue bound; Ipopt and SCS
  enforce positive definiteness (with the shift α for SCS) only.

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

    # Manifold-optimization solver settings (optimizer = "manopt")
    manopt_method::String       = "barrier"        # "barrier" | "parametrized"
    manopt_solver::String       = "trust_regions"  # "trust_regions" | "conjugate_gradient" | "gradient_descent"
    manopt_use_hessian::Bool    = true             # exact Riemannian Hessian for trust regions
    manopt_upper::Union{Nothing,Real} = nothing    # upper eigenvalue bound of P (nothing → (1-α)/ν)
    manopt_grad_tol::Real       = 1e-8             # inner tolerance on the Riemannian gradient norm
    manopt_gap_tol::Real        = 1e-8             # tolerance on the Frank–Wolfe gap (bound on J(P) - J*)
    manopt_max_iter::Int        = 1000             # iteration cap per inner solve (barrier) / total (parametrized)
    manopt_chunk::Int           = 100              # iterations between gap checks (parametrized)
    manopt_tr_radius::Union{Nothing,Real} = 1.0    # maximum trust-region radius (nothing → Manopt default)
    manopt_init_margin::Real    = 0.05             # relative margin when clipping the initial P into the interval
    barrier_tau0::Real          = 1e-2             # initial barrier weight
    barrier_tau_factor::Real    = 10.0             # reduction factor of τ between outer iterations
    barrier_tau_final::Real     = 1e-8             # final barrier weight

    @assert (polynomial_order > 0 && iseven(polynomial_order)) "The polynomial order of the SOS Lyapunov ansatz must be a positive even integer (2, 4, 6, ...)."
    @assert (optimize_PandQ in ["P", "joint", "alternate"]) "Optimize P and Q options are: P, joint, and alternate."
    @assert (optimizer in ["ipopt", "Ipopt", "SCS", "manopt", "Manopt"]) "Optimizer options are: Ipopt, SCS, and manopt."
    @assert !(optimizer == "SCS" && optimize_PandQ == "joint") "SCS does not support optimizing P and Q together."
    @assert !(optimizer in ["manopt", "Manopt"] && optimize_PandQ == "joint") "The manopt optimizer does not support optimizing P and Q together."
    @assert (manopt_method in ["barrier", "parametrized"]) "manopt_method options are: barrier and parametrized."
    @assert (manopt_solver in ["trust_regions", "conjugate_gradient", "gradient_descent"]) "manopt_solver options are: trust_regions, conjugate_gradient, and gradient_descent."
    @assert (barrier_tau0 > 0 && barrier_tau_factor > 1 && barrier_tau_final > 0) "Barrier schedule requires barrier_tau0 > 0, barrier_tau_factor > 1, barrier_tau_final > 0."
    @assert !(optimize_PandQ == "joint" && polynomial_order != 2) "Joint optimization of P and Q only supports the quadratic (degree-2) ansatz."
    @assert !(assume_nonorthogonal && polynomial_order != 2) "The nonorthogonal formulation only supports the quadratic (degree-2) ansatz."
end
