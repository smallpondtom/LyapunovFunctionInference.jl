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

end
