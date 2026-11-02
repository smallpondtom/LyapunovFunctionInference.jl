"""
Fixed-step fourth-order Runge–Kutta integration of ẋ = f(x).
"""

function rk4_step(f, x, dt)
    try
        k1 = f(x)
        k2 = f(x + dt / 2 * k1)
        k3 = f(x + dt / 2 * k2)
        k4 = f(x + dt * k3)
        return x + dt / 6 * (k1 + 2k2 + 2k3 + k4)
    catch e
        # A stage overflowed into a domain error of f (e.g. cos(Inf) after exp overflow)
        e isa DomainError || rethrow()
        return fill(Inf, length(x))
    end
end

diverged(x; blowup=1e6) = !all(isfinite, x) || norm(x) > blowup

"""
    rk4(f, x0; tf, dt) → Matrix

States at `t = 0, dt, …, tf` as columns. A divergent trajectory is cut off at
the step where it blows up, with its last state set to `Inf`, so it fails any
convergence test.
"""
function rk4(f, x0; tf, dt)
    X = [x0]
    for _ in 1:round(Int, tf / dt)
        x = rk4_step(f, X[end], dt)
        if diverged(x)
            push!(X, fill(Inf, length(x0)))
            break
        end
        push!(X, x)
    end
    return reduce(hcat, X)
end

"""
    converges(f, x0; tf, dt, τconv) → Bool

Whether the trajectory from `x0` ends within `τconv` of the origin at `tf`.
Stops early once the state is within `τconv/100` of the (asymptotically
stable) origin or has diverged.
"""
function converges(f, x0; tf, dt, τconv)
    x = x0
    for _ in 1:round(Int, tf / dt)
        x = rk4_step(f, x, dt)
        norm(x) <= τconv / 100 && return true
        diverged(x) && return false
    end
    return norm(x) <= τconv
end
