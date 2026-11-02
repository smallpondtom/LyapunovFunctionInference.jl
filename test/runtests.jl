using LyapunovFunctionInference
using LinearAlgebra
using Test
import Random

Random.seed!(1234)

const LFI = LyapunovFunctionInference

@testset "LyapunovFunctionInference" begin

    @testset "SOS basis dimensions" begin
        for N in (2, 3, 5), ν in 1:4
            d = LFI.sos_basis_dimension(N, ν)
            @test d == binomial(N + ν, ν) - 1
            @test LFI.sos_basis_order(N, d) == ν
        end
    end

    @testset "SOS basis vector and product rule" begin
        N = 2
        f = x -> [-x[2]; x[1] - (1 - x[1]^2) * x[2]]  # time-reversed Van der Pol
        x = [0.7, -0.4]
        xdot = f(x)
        ε = 1e-7
        for ν in 1:3
            d = LFI.sos_basis_dimension(N, ν)
            z = LFI.sos_basis_vector(x, ν)
            @test length(z) == d
            # zdot must equal the directional derivative of z along xdot
            zdot = LFI.sos_basis_vector_derivative(x, xdot, ν)
            fd = (LFI.sos_basis_vector(x + ε * xdot, ν) - LFI.sos_basis_vector(x - ε * xdot, ν)) / (2ε)
            @test isapprox(zdot, fd; atol=1e-5)
        end
    end

    @testset "SOS Lyapunov function closures" begin
        N = 2
        f = x -> [-x[2]; x[1] - (1 - x[1]^2) * x[2]]
        x = [0.5, 0.3]
        for ν in 1:3
            d = LFI.sos_basis_dimension(N, ν)
            A = randn(d, d)
            P = A * A' + I
            V, Vdot = LFI.sos_lyapunov_functions(P, N; f=f)
            z = LFI.sos_basis_vector(x, ν)
            @test isapprox(V(x), z' * P * z)
            # V̇ via finite difference along the flow
            ε = 1e-6
            xdot = f(x)
            fdV = (V(x + ε * xdot) - V(x - ε * xdot)) / (2ε)
            @test isapprox(Vdot(x), fdV; atol=1e-4, rtol=1e-4)
            # two-argument (fully data-driven) version
            _, Vdot2 = LFI.sos_lyapunov_functions(P, N)
            @test isapprox(Vdot2(x, xdot), Vdot(x))
        end
    end

    @testset "SOS snapshot matrices match closures" begin
        N = 2
        K = 50
        f = x -> [-x[2]; x[1] - (1 - x[1]^2) * x[2]]
        X = randn(N, K)
        Xdot = reduce(hcat, [f(x) for x in eachcol(X)])
        for ν in 1:3
            Z, Zdot = LFI.sos_basis_snapshots(X, Xdot, ν)
            d = size(Z, 1)
            @test d == LFI.sos_basis_dimension(N, ν)
            @test size(Z) == (d, K) && size(Zdot) == (d, K)
            A = randn(d, d)
            P = A * A' + I
            V, Vdot = LFI.sos_lyapunov_functions(P, N; f=f)
            for k in 1:K
                @test isapprox(Z[:, k]' * P * Z[:, k], V(X[:, k]); rtol=1e-10, atol=1e-10)
                @test isapprox(2 * Zdot[:, k]' * P * Z[:, k], Vdot(X[:, k]); rtol=1e-10, atol=1e-10)
            end
        end
    end

    @testset "LyapInf on a linear system (quadratic ansatz)" begin
        # ẋ = Ax with A stable; a quadratic Lyapunov function must exist and
        # the inferred P must be positive definite with V̇ < 0 on the data.
        A = [-1.0 0.5; -0.5 -1.0]
        K = 300
        X = 2.0 .* randn(2, K)
        Xdot = A * X
        options = LFI.LyapInfOptions(optimizer="SCS", optimize_PandQ="P", polynomial_order=2)
        P, Q, cost, _ = LFI.lyapinf(X, Xdot, options; Qi=1.0 * Matrix(1.0I, 2, 2))
        @test all(eigvals(Symmetric(Matrix(P))) .> 0)
        V, Vdot = LFI.sos_lyapunov_functions(Matrix(P), 2; f=x -> A * x)
        @test all(Vdot(X[:, k]) < 0 for k in 1:K)
    end

    @testset "LyapInf via Manopt (barrier and parametrized)" begin
        # ẋ = Ax, A stable, with P_L = 0.5 I solving A'P + PA = -I. Data scaled
        # into the unit ball so that the eigenvalue interval [α, (1-α)/ν] applies.
        A = [-1.0 0.5; -0.5 -1.0]
        K = 400
        X = randn(2, K)
        X ./= maximum(norm.(eachcol(X)))
        Xdot = A * X
        Q = Matrix(1.0I, 2, 2)
        α = 1e-2

        @testset "Zubov residual, gradient and Hessian" begin
            D = LFI.ZubovData(X, Xdot, Q, 1)
            P = [0.6 0.1; 0.1 0.4]
            # cost against the closure definition of the residual
            V, Vdot = LFI.sos_lyapunov_functions(P, 2)
            r = [Vdot(X[:, k], Xdot[:, k]) + (X[:, k]' * Q * X[:, k]) * (1 - V(X[:, k])) for k in 1:K]
            @test isapprox(LFI.zubov_cost(D, P), sum(abs2, r) / K; rtol=1e-12)
            # gradient and Hessian against finite differences
            E, _ = LFI.zubov_egrad(D, P)
            U = [0.3 -0.2; -0.2 0.5]
            ϵ = 1e-6
            dJ = (LFI.zubov_cost(D, P + ϵ * U) - LFI.zubov_cost(D, P - ϵ * U)) / (2ϵ)
            @test isapprox(dot(E, U), dJ; rtol=1e-6, atol=1e-9)
            HU = LFI.zubov_ehess(D, U)
            dE = (LFI.zubov_egrad(D, P + ϵ * U)[1] - LFI.zubov_egrad(D, P - ϵ * U)[1]) / (2ϵ)
            @test isapprox(HU, dE; rtol=1e-6, atol=1e-9)
            # Frank–Wolfe gap is nonnegative and zero at an unconstrained stationary point
            @test LFI.frank_wolfe_gap(E, P, α, 1 - α) >= 0
            @test abs(LFI.frank_wolfe_gap(zeros(2, 2), P, α, 1 - α)) < 1e-14
        end

        # γ = 1 lies inside the window [α/λmin(P_L), (1-α)/λmax(P_L)] = [0.02, 1.98],
        # so the constraints are inactive and both methods must agree.
        results = Dict{String,Matrix{Float64}}()
        for method in ("barrier", "parametrized")
            options = LFI.LyapInfOptions(optimizer="manopt", optimize_PandQ="P", polynomial_order=2,
                                         α=α, manopt_method=method)
            P, cost, info = LFI.optimize_lyapunov_manopt(X, Xdot, Q, options)
            λ = eigvals(Symmetric(P))
            @test all(α .< λ .< 1 - α)
            @test norm(P - P') < 1e-12
            @test info.gap <= 1e-6
            @test isapprox(cost, LFI.zubov_cost(LFI.ZubovData(X, Xdot, Q, 1), P))
            V, Vdot = LFI.sos_lyapunov_functions(P, 2; f=x -> A * x)
            @test all(Vdot(X[:, k]) < 0 for k in 1:K)
            results[method] = P
            # the lyapinf front end dispatches to the same solver
            P2, _, cost2, _ = LFI.lyapinf(X, Xdot, options; Qi=Q)
            @test isapprox(P2, P; rtol=1e-6, atol=1e-8)
            @test isapprox(cost2, cost; rtol=1e-6, atol=1e-12)
        end
        @test isapprox(results["barrier"], results["parametrized"]; rtol=1e-3, atol=1e-5)

        # γ far below the window: the lower bound becomes active and λmin(P) sits on α.
        γ = 1e-3
        for method in ("barrier", "parametrized")
            options = LFI.LyapInfOptions(optimizer="manopt", optimize_PandQ="P", polynomial_order=2,
                                         α=α, manopt_method=method)
            P, _, info = LFI.optimize_lyapunov_manopt(X, Xdot, γ * Q, options)
            λ = eigvals(Symmetric(P))
            @test α < minimum(λ) < α + 1e-2
            @test maximum(λ) < 1 - α
        end

        # Quartic ansatz (ν = 2): interval [α, (1-α)/2]; γ = 0.5 keeps the
        # leading block γ P_L = 0.25 I in the interior.
        ν = 2
        for method in ("barrier", "parametrized")
            options = LFI.LyapInfOptions(optimizer="manopt", optimize_PandQ="P", polynomial_order=2ν,
                                         α=α, manopt_method=method)
            P, cost, info = LFI.optimize_lyapunov_manopt(X, Xdot, 0.5 * Q, options)
            λ = eigvals(Symmetric(P))
            @test size(P, 1) == LFI.sos_basis_dimension(2, ν)
            @test all(α .< λ .< (1 - α) / ν)
            @test info.gap <= 1e-6
            V, Vdot = LFI.sos_lyapunov_functions(P, 2; f=x -> A * x)
            @test all(Vdot(X[:, k]) < 0 for k in 1:K)
        end
    end

    @testset "Sampling-based certificate" begin
        # Linear system with P = 0.5 I: g(x) = x'(A'P + PA)x = -‖x‖², so every
        # node has margin and the level is capped by the domain, c = λmin(P)(1-δ)².
        A = [-1.0 0.5; -0.5 -1.0]
        f = x -> A * x
        P = Matrix(0.5I, 2, 2)
        L_f = 1.01 * opnorm(A)
        grid = LFI.CertificateGrid(f, 2, 200)
        @test grid.s ≈ 0.01
        @test grid.δ ≈ 0.01 * sqrt(2) / 2
        @test all(norm.(eachcol(grid.Y)) .<= 1)
        @test grid.norms ≈ norm.(eachcol(grid.Y))
        @test grid.F ≈ A * grid.Y
        res = LFI.certify_level(P, grid; L_f=L_f, r=0.2)
        @test res.certified
        @test res.limiting == :domain
        @test res.G1 == 1.0 && res.G2 == 1.0
        @test isapprox(res.c, 0.5 * (1 - grid.δ)^2; rtol=1e-6)
        @test res.max_g_in_level < res.threshold
        # batched evaluation gives the same grid
        grid_b = LFI.CertificateGrid(X -> A * X, 2, 200; batched=true)
        @test grid_b.F == grid.F
        # the one-call form
        res1 = LFI.certify_level(P, f, 2, 200; L_f=L_f, r=0.2)
        @test res1.c == res.c

        # 2D quadratic system (conference paper, Example 1) scaled by R = 3:
        # f(x) = [-2x1 + 3x1x2; -x2 + 3x1x2]; its Jacobian is bounded in Frobenius
        # norm by sqrt(25 + 18 + 16) < 8 on the unit ball.  P solves the Lyapunov
        # equation of the linear part with Q = I.  The region g ≥ 0 enters the
        # ball, so the level is capped by the decrease test.
        f2 = x -> [-2x[1] + 3x[1] * x[2]; -x[2] + 3x[1] * x[2]]
        P2 = [0.25 0.0; 0.0 0.5]
        grid2 = LFI.CertificateGrid(f2, 2, 1000)
        res2 = LFI.certify_level(P2, grid2; L_f=8.0, r=0.3)
        @test res2.certified
        @test res2.limiting == :decrease
        @test res2.c_lo < res2.c < res2.c_hi
        @test res2.violation.g >= res2.threshold
        @test res2.violation.V - res2.G1 * grid2.δ > res2.c
        @test res2.max_g_in_level < res2.threshold
        # below the Monte Carlo estimate of c*, which converges to c* from below
        # while the certified level stays below c* by at least G1 δ
        V2, Vdot2 = LFI.sos_lyapunov_functions(P2, 2; f=f2)
        c_mc = LFI.sample_maxlevelsurface(V2, Vdot2, 200_000, 2, (-1.0, 1.0); method="memory")
        @test res2.c <= c_mc
        # a coarser grid certifies no more
        res2c = LFI.certify_level(P2, LFI.CertificateGrid(f2, 2, 400); L_f=8.0, r=0.3)
        @test !res2c.certified || res2c.c <= res2.c
        # an absurd Lipschitz constant certifies nothing
        res_fail = LFI.certify_level(P2, grid2; L_f=1e6, r=0.3)
        @test !res_fail.certified && isnan(res_fail.c) && res_fail.limiting == :none
        # user-supplied constants override the computed ones
        res_o = LFI.certify_level(P2, grid2; L_f=8.0, r=0.3, G1=1.0, G2=1.0, c_hi=0.2)
        @test res_o.G1 == 1.0 && res_o.c_hi == 0.2

        # constants for p = 2: positive and reducing to the p = 1 values on the
        # quadratic block when the higher-order block is absent is not required;
        # just check the structure
        d2 = LFI.sos_basis_dimension(2, 2)
        κ = LFI.certificate_constants(Matrix(0.3I, d2, d2), 2)
        @test κ.p == 2 && κ.G1 > 0 && κ.G2 > κ.G1
        @test length(LFI._monomial_exponents(2, 2)) == d2
        # heuristic Lipschitz estimate is of the right order for the linear system
        @test 0.9 * opnorm(A) <= LFI.estimate_lipschitz_constant(f, 2; samples=200, safety=1.0) <= 1.1 * opnorm(A)
    end

end

@testset "Ray sampling estimate of the level" begin
    rng = Random.MersenneTwister(7)

    # V and Vdot of the Gram form at a single point
    # solution of A'P + PA = -Q
    lyapsolve(A, Q) = (n = size(A, 1); Matrix(Symmetric(reshape(-(kron(I(n), A') + kron(A', I(n))) \ vec(Q), n, n))))

    VVdot(P, x, f, p) = begin
        Z, Zd = LFI.sos_basis_snapshots(reshape(x, :, 1), reshape(f(x), :, 1), p)
        (Z' * P * Z)[1], 2 * (Zd' * P * Z)[1]
    end

    @testset "PolynomialDynamics" begin
        A = [-2.0 0.0; 0.0 -1.0]
        H = [0.0 1.5 1.5 0.0; 0.0 1.5 1.5 0.0]            # redundant quadratic operator (n^2 columns)
        Hu = [0.0 3.0 0.0; 0.0 3.0 0.0]                     # unique quadratic operator (x1^2, x1x2, x2^2)
        Dr = LFI.PolynomialDynamics([A, H])
        Du = LFI.PolynomialDynamics([A, Hu])
        x = [0.3, -0.7]
        fx = A * x + [3x[1]*x[2], 3x[1]*x[2]]
        @test Dr(x) ≈ fx
        @test Du(x) ≈ fx
        X = randn(rng, 2, 5)
        @test Dr(X) ≈ Du(X)
        @test length(Dr) == 2
        # absent degree given as an empty matrix
        G = zeros(2, 4); G[1, 1] = -1.0                      # unique cubic: x1^3, x1^2x2, x1x2^2, x2^3
        Dc = LFI.PolynomialDynamics([A, zeros(2, 0), G])
        @test Dc(x) ≈ A * x + [-x[1]^3, 0.0]
    end

    @testset "Linear system: no failure of the decrease condition" begin
        A = [-1.0 0.5; 0.0 -2.0]
        P = lyapsolve(A, Matrix(1.0I, 2, 2))
        res = LFI.ray_maxlevel(P, LFI.PolynomialDynamics([A]), 2; n_directions=500, batch=250, refine=2, rng=rng)
        @test res.p == 1
        @test res.c_hat == Inf
        @test res.c_level ≈ eigmin(P)
        @test res.c_cap_sampled >= eigmin(P)
        @test all(isnan, res.x_hat)
        @test res.eta ≈ log(1e6) / 500
    end

    @testset "Quadratic system, p = 1: witness, routes, reference" begin
        A = [-2.0 0.0; 0.0 -1.0]
        Hu = [0.0 3.0 0.0; 0.0 3.0 0.0]
        D = LFI.PolynomialDynamics([A, Hu])
        f(x) = D(x)
        P = [0.25 0.0; 0.0 0.5]

        res = LFI.ray_maxlevel(P, D, 2; n_directions=2000, batch=500, refine=10, rng=rng)
        @test isfinite(res.c_hat) && res.c_hat > 0
        @test norm(res.x_hat) <= 1 + 1e-12
        Vh, Vdh = VVdot(P, res.x_hat, f, 1)
        @test Vh ≈ res.c_hat atol = 1e-10
        @test Vdh >= -1e-8
        @test res.c_level ≈ min(res.c_hat, 0.25)
        @test res.c_cap_lower ≈ 0.25

        # black-box route agrees with the exact polynomial route
        resb = LFI.ray_maxlevel(P, f, 2; n_directions=2000, batch=500, refine=10, K=64, nbisect=40, rng=Random.MersenneTwister(7))
        @test isapprox(resb.c_hat, res.c_hat; rtol=1e-3)
        Vhb, Vdhb = VVdot(P, resb.x_hat, f, 1)
        @test Vhb ≈ resb.c_hat atol = 1e-10
        @test Vdhb >= -1e-8
        # batched black box
        resbb = LFI.ray_maxlevel(P, X -> D(X), 2; n_directions=1000, batch=500, refine=5, batched=true, rng=Random.MersenneTwister(1))
        @test isapprox(resbb.c_hat, res.c_hat; rtol=1e-3)

        # dense polar reference: min of V over all bad grid points
        ref = Inf
        for θ in range(0, 2π, length=20001)[1:end-1], t in range(1e-3, 1, length=2001)
            x = t .* [cos(θ), sin(θ)]
            v, vd = VVdot(P, x, f, 1)
            vd >= 0 && (ref = min(ref, v))
        end
        @test res.c_hat <= ref + 1e-6                        # exact radial solve beats the grid
        @test isapprox(res.c_hat, ref; rtol=1e-3)
    end

    @testset "Gram form p = 2" begin
        A = [-2.0 0.0; 0.0 -1.0]
        Hu = [0.0 3.0 0.0; 0.0 3.0 0.0]
        D = LFI.PolynomialDynamics([A, Hu])
        f(x) = D(x)
        d = LFI.sos_basis_dimension(2, 2)
        M = randn(Random.MersenneTwister(3), d, d)
        P = Matrix(Symmetric(0.3I + 0.02 * M * M'))
        res = LFI.ray_maxlevel(P, D, 2; n_directions=2000, batch=500, refine=10, rng=rng)
        @test res.p == 2
        @test isfinite(res.c_hat)
        Vh, Vdh = VVdot(P, res.x_hat, f, 2)
        @test Vh ≈ res.c_hat atol = 1e-9
        @test Vdh >= -1e-8
        resb = LFI.ray_maxlevel(P, f, 2; n_directions=2000, batch=500, refine=10, K=96, nbisect=40, rng=Random.MersenneTwister(7))
        @test isapprox(resb.c_hat, res.c_hat; rtol=2e-3)
        @test res.c_cap_lower ≈ eigmin(P)
        @test res.c_cap_sampled >= res.c_cap_lower - 1e-12
    end

    @testset "Cubic operator, n = 3" begin
        A = [-1.0 0.2 0.0; 0.0 -1.5 0.1; 0.0 0.0 -0.8]
        G = zeros(3, 3^3); G[1, 1] = 2.0; G[2, 14] = 1.5     # redundant cubic: x1^3 and x2^3 (index 14 = (2,2,2))
        D = LFI.PolynomialDynamics([A, zeros(3, 0), G])
        x = [0.4, -0.3, 0.9]
        @test D(x) ≈ A * x + [2x[1]^3, 1.5x[2]^3, 0.0]
        P = lyapsolve(A, Matrix(1.0I, 3, 3))
        res = LFI.ray_maxlevel(P, D, 3; n_directions=3000, batch=1000, refine=10, rng=rng)
        resb = LFI.ray_maxlevel(P, x -> D(x), 3; n_directions=3000, batch=1000, refine=10, K=64, nbisect=40, rng=Random.MersenneTwister(7))
        @test isfinite(res.c_hat)
        Vh, Vdh = VVdot(P, res.x_hat, x -> D(x), 1)
        @test Vh ≈ res.c_hat atol = 1e-10
        @test Vdh >= -1e-8
        @test isapprox(resb.c_hat, res.c_hat; rtol=2e-3)
    end
end
