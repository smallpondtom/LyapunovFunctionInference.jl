"""
Benchmark dynamical systems ẋ = f(x), written in their original coordinates
with the stable equilibrium at the origin.
"""

"""
2D quadratic system (Tesi et al. 1996; Hachicho 2007; Najafi et al. 2016).
"""
quad2d() = x -> [-2x[1] + x[1] * x[2]; -x[2] + x[1] * x[2]]

"""
Damped nonlinear pendulum.
"""
nonlinear_pendulum() = x -> [x[2]; -sin(x[1]) - 0.5x[2]]

"""
Lotka–Volterra predator–prey model, shifted to the coexistence equilibrium.
"""
lotka_volterra() = x -> [-1.5x[1] - 1.5x[2] - 0.5x[1]^2 - 0.5x[1] * x[2]; 3x[1] + x[1] * x[2]]

"""
Inverted pendulum with damping `b` under the linear feedback `u = -k₁x₁ - k₂x₂`
saturated at `|u| ≤ umax`. Since `umax < 1` the actuator cannot hold the
pendulum beyond `|x₁| = asin(umax)`, which bounds the stability region.
"""
saturated_pendulum(; b=0.5, k=(3.0, 2.0), umax=0.8) =
    x -> [x[2]; sin(x[1]) - b * x[2] + clamp(-k[1] * x[1] - k[2] * x[2], -umax, umax)]

"""
3D cubic system (Hachicho 2007; Najafi et al. 2016).
"""
cubic3d() = x -> [-x[1] + x[2] * x[3]^2; -x[2] - x[1] * x[2]; -x[3]]

"""
Time-reversed Van der Pol oscillator with damping `μ`. The stability region of
the origin is bounded by the limit cycle of the forward-time oscillator.
"""
vanderpol(μ) = x -> [-x[2]; x[1] - μ * (1 - x[1]^2) * x[2]]

"""
Two-machine power system with load angle `δ`, shifted to the equilibrium.
"""
twomachine(δ) = x -> [x[2]; -0.5x[2] - sin(x[1] + δ) + sin(δ)]

"""
    vanderpol_limit_cycle(μ) → Vector{Point2f}

One period of the limit cycle of the forward-time Van der Pol oscillator, the
boundary of the true stability region of `vanderpol(μ)`.
"""
function vanderpol_limit_cycle(μ; tf=100.0, dt=0.01, period_samples=1000)
    forward = x -> -vanderpol(μ)(x)
    X = rk4(forward, [2.0, 0.0]; tf=tf, dt=dt)
    return [Point2f(x) for x in eachcol(X[:, end-period_samples+1:end])]
end

## Homogeneous operators of the polynomial benchmarks

"""
    kron_operator(n, m, entries) → Matrix

Operator of degree `m` acting on the Kronecker power `x^{⊗m}` (`n^m` columns),
from `entries = [(row, (i₁, …, i_m), c), …]`, each adding `c xᵢ₁⋯xᵢₘ` to
component `row`.
"""
function kron_operator(n, m, entries)
    op = zeros(n, n^m)
    for (row, idx, c) in entries
        col = 1 + sum((idx[k] - 1) * n^(m - k) for k in 1:m)
        op[row, col] += c
    end
    return op
end

# Operators [A, F, E] of f(x) = Ax + F x^{⊗2} + E x^{⊗3}, for the exact ray
# sampling of the level (PolynomialDynamics); each matches the model above.
quad2d_operators() = [[-2.0 0.0; 0.0 -1.0], kron_operator(2, 2, [(1, (1, 2), 1.0), (2, (1, 2), 1.0)])]
lotka_volterra_operators() = [[-1.5 -1.5; 3.0 0.0],
                              kron_operator(2, 2, [(1, (1, 1), -0.5), (1, (1, 2), -0.5), (2, (1, 2), 1.0)])]
cubic3d_operators() = [-Matrix(1.0I, 3, 3), kron_operator(3, 2, [(2, (1, 2), -1.0)]),
                       kron_operator(3, 3, [(1, (2, 3, 3), 1.0)])]
vanderpol_operators(μ) = [[0.0 -1.0; 1.0 -μ], zeros(2, 4), kron_operator(2, 3, [(2, (1, 1, 2), μ)])]
