# 2D Zubov example
function Zubov1D()
    A = -1.0
    G = 1.0
    E = 1.0
    return LnL.Operators(A=A, A3u=E, A3=G)
end


function Zubov2D()
    A = [-1.0 0.0; 0.0 -1.0]
    G = UniqueKronecker.makeCubicOp(2, [(1,1,2,1)], [2.0])
    E = UniqueKronecker.eliminate(G,3)
    return LnL.Operators(A=A, A3u=E, A3=G)
end


# 2D quadratic example
function Quad2D() 
    A = [-2.0 0.0; 0.0 -1.0]
    H = UniqueKronecker.makeQuadOp(2, [(1,2,1), (1,2,2)], [1.0, 1.0])
    F = UniqueKronecker.eliminate(H,2)
    return LnL.Operators(A=A, A2u=F, A2=H)
end


# Lotka-Volterra predator-prey model
function LotkaVolterra()
    A = zeros(2,2)
    A[1,1] = -1.5
    A[1,2] = -1.5
    A[2,1] = 3.0
    H = UniqueKronecker.makeQuadOp(2, [(1,1,1), (1,2,1), (1,2,2)], [-0.5, -0.5, 1.0])
    F = UniqueKronecker.eliminate(H,2)
    return LnL.Operators(A=A, A2u=F, A2=H)
end

# 2D cubic example
function Cubic2D()
    A = [-1.0 0.0; 0.0 -1.0]
    G = UniqueKronecker.makeCubicOp(2, [(1,1,2,1)], [2.0])
    E = UniqueKronecker.eliminate(G,3)
    return LnL.Operators(A=A, A3u=E, A3=G)
end

# Van der Pol oscillator (cubic)
function VanDerPol_cubic(μ::Real)
    A = zeros(2,2)
    A[1,2] = -1.0
    A[2,1] = 1.0
    A[2,2] = -μ
    G = UniqueKronecker.makeCubicOp(2, [(1,1,2,2)], [μ])
    # G = zeros(2,8)
    # G[2,2] = μ/3
    # G[2,3] = μ/3
    # G[2,5] = μ/3
    E = UniqueKronecker.eliminate(G,3)
    return LnL.Operators(A=A, A3u=E, A3=G)
end

# Van der Pol oscillator (quadratic)
function VanDerPol_quadratic()
    A = zeros(2,2)
    A[1,2] = 1.0
    A[2,1] = -1.0
    A[2,2] = -0.5
    H = UniqueKronecker.makeQuadOp(2, [(1,2,2), (2,2,2)], [-0.5, -0.1])
    F = UniqueKronecker.eliminate(H,2)
    return LnL.Operators(A=A, A2u=F, A2=H)
end

# Stable 3D 
function Stable3D()
    A = -1.0I(3)
    H = UniqueKronecker.makeQuadOp(3, [(1,2,2)], [1.0])
    G = UniqueKronecker.makeCubicOp(3, [(2,3,3,1)], [1.0])
    return LnL.Operators(A=A, A2=H, A3=G, A2u=UniqueKronecker.eliminate(H,2), A3u=UniqueKronecker.eliminate(G,3))
end


# Stable 3D with analytical DoA
function Stable3D2()
    A = -1.0I(3)
    G = UniqueKronecker.makeCubicOp(
        3, 
        [(1,1,1,1), (1,2,2,1), (1,3,3,1), 
         (2,1,1,2), (2,2,2,2), (2,3,3,2),
         (3,1,1,3), (3,2,2,3), (3,3,3,3)], 
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    )
    return LnL.Operators(A=A, A3=G, A3u=UniqueKronecker.eliminate(G,3))
end


# Nonlinear pendulum
function NonlinearPendulum()
    f = (x) -> [x[2]; -sin(x[1]) - 0.5*x[2]]
    return f
end


# Two-machine power system
function TwoMachinePowerSystem()
    A = zeros(2,2)
    A[1,2] = 1.0
    A[2,2] = -0.5
    δ = π/8
    f = (x) -> A*x + [0; -sin(x[1] + δ) + sin(δ)]
    return f
end


# Nonlinear example by Chesi
function TrigExp()
    A = zeros(2,2)
    A[1,1] = -1.0
    A[1,2] = 1.0
    A[2,1] = -1.0
    A[2,2] = -1.0
    H = UniqueKronecker.makeQuadOp(2, [(1,2,2)], [1.0])
    F = UniqueKronecker.eliminate(H,2)
    f = (x) -> A*x + F*(x ⊘ x) + [0.5 * (exp(x[1]) - 1.0); 0.5 * x[1] * sin(max(min(x[2],1e6),-1e6))*exp(x[1])]
    return f
end


# Nonlinear example by Chesi
function TrigExp2()
    A = zeros(2,2)
    A[1,1] = -1.0
    A[1,2] = 1.0
    A[2,1] = -1.0
    A[2,2] = -1.0
    H = UniqueKronecker.makeQuadOp(2, [(1,2,2)], [1.0])
    F = UniqueKronecker.eliminate(H,2)
    f = (x) -> A*x + F*(x ⊘ x) + [0.5 * (exp(x[1]) - 1.0); x[1] * cos(max(min(x[1],1e6),-1e6))]
    return f
end


# 10D synthetic example
function Synthetic10D()
    # Linear
    A = zeros(10,10)
    for i in 1:10
        if i % 2 == 0
            A[i,i] = -1.0
            A[i,i-1] = -0.5
        else
            A[i,i] = -1.0
            A[i,i+1] = 0.5
        end
    end

    # Quadratic
    idx = [(9,9,1),(1,1,3),(7,7,5),(2,2,10)]
    val = [-0.1,-0.1,0.1,0.1]
    H = UniqueKronecker.makeQuadOp(10, idx, val)
    F = UniqueKronecker.eliminate(H,2)
    return LnL.Operators(A=A, A2u=F, A2=H)
end


# Networked Van der Pol oscillator
function NetworkedVanDerPol(μ::AbstractArray{<:Real,1}, Z::AbstractArray{<:Real,2}, Ad::AbstractArray{<:Real,2})
    N = length(μ)
    A = zeros(2N,2N)
    quad = Dict(:idx=>Tuple{Int,Int,Int}[], :val=>Float64[])
    cube = Dict(:idx=>Tuple{Int,Int,Int,Int}[], :val=>Float64[])
    for i in 1:N
        # indices for i-th Van der Pol oscillator
        i1 = 2(i-1) + 1
        i2 = 2i

        # Fill in the linear part
        A[i1,i2] = -1.0
        A[i2,i1] = 1.0
        A[i2,i2] = -μ[i]

        # Fill in the cubic part
        push!(cube[:idx], (i1,i1,i2,i2))
        push!(cube[:val], μ[i])

        # Fill in the quadratic part
        for j in 1:N
            # j1 = 2*(j-1) + 1
            j2 = 2j
            if i != j
                if !iszero(Ad[i,j])
                    ζij = Z[i,j]
                    push!(quad[:idx], (i1,j2,i2))
                    push!(quad[:val], ζij)
                end
            end
        end
    end
    H = UniqueKronecker.makeQuadOp(2N, quad[:idx], quad[:val])
    F = UniqueKronecker.eliminate(H,2)
    G = UniqueKronecker.makeCubicOp(2N, cube[:idx], cube[:val])
    E = UniqueKronecker.eliminate(G,3)
    return LnL.Operators(A=A, A2u=F, A2=H, A3u=E, A3=G)
end


## ODE models
function lin_quad_model!(xdot, x, p, t)
    A, F = p[1], p[2]
    xdot .= A * x + F * (x ⊘ x)
end

function lin_cubic_model!(xdot, x, p, t)
    A, E = p[1], p[2]
    xdot .= A * x + E * ⊘(x,x,x)
end

function lin_quad_cubic_model!(xdot, x, p, t)
    A, F, E = p[1], p[2], p[3]
    xdot .= A * x + F * (x ⊘ x) + E * ⊘(x,x,x)
end

function nonlinear_model!(xdot, x, f, t)
    xdot .= f(x)
end