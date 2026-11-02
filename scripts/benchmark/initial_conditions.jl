"""
Initial conditions of the training trajectories.
"""

"""
    circle_ic(r, n) → ICs

`n` points equally spaced on the circle of radius `r`.
"""
circle_ic(r, n) = [r * [cos(θ), sin(θ)] for θ in range(0, 2π, length=n + 1)[1:n]]

"""
    sphere_ic(r, n) → ICs

`n` points nearly equally spaced on the sphere of radius `r` (Fibonacci lattice).
"""
function sphere_ic(r, n)
    golden_angle = π * (3 - sqrt(5))
    return map(0:n-1) do i
        z = 1 - 2(i + 0.5) / n
        ρ = sqrt(1 - z^2)
        r * [ρ * cos(golden_angle * i), ρ * sin(golden_angle * i), z]
    end
end

"""
    ball_ic(r, n, dim; rng) → ICs

`n` points drawn uniformly from the ball of radius `r` in `dim` dimensions.
"""
function ball_ic(r, n, dim; rng=Random.default_rng())
    return map(1:n) do _
        v = randn(rng, dim)
        r * rand(rng)^(1 / dim) * v / norm(v)
    end
end
