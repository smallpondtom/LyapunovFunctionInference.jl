# 2D quadratic example
function Quad2D() 
    A = [-2.0 0.0; 0.0 -1.0]
    H = LnL.makeQuadOp(2, [(1,2,1), (1,2,2)], [1.0, 1.0])
    F = LnL.eliminate(H,2)
    return LnL.Operators(A=A, A2u=F, A2=H)
end


# Lotka-Volterra predator-prey model
function LotkaVolterra()
    A = zeros(2,2)
    A[1,1] = -1.5
    A[1,2] = -1.5
    A[2,1] = 3.0
    H = LnL.makeQuadOp(2, [(1,1,1), (1,2,1), (1,2,2)], [-0.5, -0.5, 1.0])
    F = LnL.eliminate(H,2)
    return LnL.Operators(A=A, A2u=F, A2=H)
end

# 2D cubic example
function Cubic2D()
    A = [-1.0 0.0; 0.0 -1.0]
    G = LnL.makeCubicOp(2, [(1,1,2,1)], [2.0])
    E = LnL.eliminate(G,3)
    return LnL.Operators(A=A, A3u=E, A3=G)
end

# Van der Pol oscillator (cubic)
function VanDerPol_cubic(μ::Real)
    A = zeros(2,2)
    A[1,2] = -1.0
    A[2,1] = 1.0
    A[2,2] = -μ
    G = LnL.makeCubicOp(2, [(1,1,2,2)], [μ])
    # G = zeros(2,8)
    # G[2,2] = μ/3
    # G[2,3] = μ/3
    # G[2,5] = μ/3
    E = LnL.eliminate(G,3)
    return LnL.Operators(A=A, A3u=E, A3=G)
end

# Van der Pol oscillator (quadratic)
function VanDerPol_quadratic()
    A = zeros(2,2)
    A[1,2] = 1.0
    A[2,1] = -1.0
    A[2,2] = -0.5
    H = LnL.makeQuadOp(2, [(1,2,2), (2,2,2)], [-0.5, -0.1])
    F = LnL.eliminate(H,2)
    return LnL.Operators(A=A, A2u=F, A2=H)
end

# Stable 3D 
function Stable3D()
    A = -1.0I(3)
    H = LnL.makeQuadOp(3, [(1,2,2)], [1.0])
    G = LnL.makeCubicOp(3, [(2,3,3,1)], [1.0])
    return LnL.Operators(A=A, A2=H, A3=G, A2u=LnL.eliminate(H,2), A3u=LnL.eliminate(G,3))
end


# Stable 3D with analytical DoA
function Stable3D2()
    A = -1.0I(3)
    G = LnL.makeCubicOp(
        3, 
        [(1,1,1,1), (1,2,2,1), (1,3,3,1), 
         (2,1,1,2), (2,2,2,2), (2,3,3,2),
         (3,1,1,3), (3,2,2,3), (3,3,3,3)], 
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    )
    return LnL.Operators(A=A, A3=G, A3u=LnL.eliminate(G,3))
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
    H = LnL.makeQuadOp(2, [(1,2,2)], [1.0])
    F = LnL.eliminate(H,2)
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
    H = LnL.makeQuadOp(2, [(1,2,2)], [1.0])
    F = LnL.eliminate(H,2)
    f = (x) -> A*x + F*(x ⊘ x) + [0.5 * (exp(x[1]) - 1.0); x[1] * cos(max(min(x[1],1e6),-1e6))]
    return f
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