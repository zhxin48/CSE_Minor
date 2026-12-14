module LineSolver
using LinearAlgebra, SparseArrays

export solve_line

function reference_solution(x, c, left, right, power)
    if isnothing(power) || iszero(power)
        return c*sinpi(x) + (1-x)*left + x*right
    elseif power == 1
        # -u'' - 2u = f - left - right.
        k = sqrt(2)
        return c*pi^2/(pi^2-2)*sinpi(x) + (left+right)/2 +
               (right-left)/2*sin(k*(x-0.5))/sin(k/2)
    elseif power == 2
        # -u'' = f + 2x(right-left) - 2right + 2 integral(u).
        delta = right-left
        moment = (6/5)*(2c/pi + (left+right)/2 + delta/12 - right/6)
        return c*sinpi(x) + (1-x)*left + x*right +
               delta*(x-x^3)/3 + (moment-right)*x*(1-x)
    end
    return nothing
end

"""P1 on [0,1] with componentwise Dirichlet data and optional derivative-kernel term."""
function solve_line(n::Int; left=[0.0], right=[0.0], exponent=nothing)
    2 <= n <= 256 || throw(ArgumentError("cells must be between 2 and 256"))
    length(left) == length(right) in (1, 2) ||
        throw(ArgumentError("supply one or two matching boundary components"))
    all(isfinite, left) && all(isfinite, right) || throw(ArgumentError("nonfinite boundary"))
    isnothing(exponent) || (isfinite(exponent) && -0.95 <= exponent <= 2) ||
        throw(ArgumentError("kernel exponent must be between -0.95 and 2"))
    x = collect(range(0.0, 1.0; length=n+1))
    h = 1/n
    A = spdiagm(-1 => fill(-1/h, n), 0 => fill(2/h, n+1), 1 => fill(-1/h, n))
    A[1, 1] = A[end, end] = 1/h
    if !isnothing(exponent)
        p = exponent
        F(t) = abs(t)^(p+2) / ((p+1)*(p+2))
        C = zeros(n+1, n+1)
        for i in 1:n, j in 1:n
            a, b = x[i], x[i+1]
            c, d = x[j], x[j+1]
            w = (F(b-c)-F(a-c)-F(b-d)+F(a-d))/h^2
            C[i,j] += w
            C[i+1,j+1] += w
            C[i+1,j] -= w
            C[i,j+1] -= w
        end
        A = Matrix(A) + C
    end

    # Two-point Gauss rule for the smooth manufactured forcing.
    rhs = zeros(n+1, length(left))
    for i in 1:n, q in (-inv(sqrt(3)), inv(sqrt(3)))
        t = (1+q)/2
        pos = x[i] + h*t
        for c in eachindex(left)
            load = h/2 * c * pi^2 * sinpi(pos)
            rhs[i,c] += (1-t)*load
            rhs[i+1,c] += t*load
        end
    end
    fixed = [1, n+1]
    free = 2:n
    u = zeros(size(rhs))
    u[1,:] = left
    u[end,:] = right
    u[free,:] = A[free,free] \ (rhs[free,:] - A[free,fixed]*u[fixed,:])
    residual = norm((A*u-rhs)[free,:])
    has_reference = isnothing(exponent) || exponent in (0, 1, 2)
    reference = has_reference ?
        [reference_solution(t, c, left[c], right[c], exponent) for t in x, c in eachindex(left)] :
        nothing
    return (; x, u, residual, reference,
            max_error=isnothing(reference) ? nothing : maximum(abs, u-reference))
end
end
