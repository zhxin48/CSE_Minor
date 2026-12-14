# Prototype: analytical inner triangle potential, fixed outer triangle rule.
using Ferrite, LinearAlgebra, Printf, Statistics
include(joinpath(@__DIR__, "..", "surface_stiffness.jl"))

function triangle_potential(x, face)
    a, b, c = face
    cross_face = cross(b-a, c-a)
    n = cross_face / norm(cross_face)
    signed_height = dot(x-a, n)
    h = abs(signed_height)
    projection = x - signed_height*n
    K3 = 0.0
    moment = zeros(3)
    for (v, w) in ((a,b), (b,c), (c,a))
        edge = w-v
        tangent = edge/norm(edge)
        outward = cross(tangent, n)
        start = dot(v-projection, tangent)
        stop = dot(w-projection, tangent)
        d = dot(v-projection, outward)
        rho = hypot(d, h)
        if iszero(rho)
            # The signed normal-distance term vanishes in this limit.
            moment += 0.5*(stop*abs(stop)-start*abs(start))*outward
        else
            L = asinh(stop/rho)-asinh(start/rho)
            K3 += d*L
            moment += 0.5*(stop*hypot(stop,rho)-start*hypot(start,rho)+rho^2*L)*outward
        end
    end
    if !iszero(h)
        u, v, w = a-x, b-x, c-x
        lu, lv, lw = norm(u), norm(v), norm(w)
        denominator = lu*lv*lw + dot(u,v)*lw + dot(v,w)*lu + dot(w,u)*lv
        angle = 2atan(abs(dot(u,cross(v,w))), denominator)
        K3 -= h*angle
    end
    # First moment of 1/R gives the three P1 source potentials.
    return K3 .* tri_barycentric(face..., projection) +
           tri_barycentric(face..., a+moment) - [1.0, 0.0, 0.0]
end

function semianalytic_ss(a, b, order)
    rule = QuadratureRule{RefTriangle}(order <= 8 ? :dunavant : :gaussjacobi, order)
    v, w = a[2]-a[1], a[3]-a[1]
    jac = norm(cross(v,w))
    S = zeros(3,3)
    for (p, weight) in zip(Ferrite.getpoints(rule), Ferrite.getweights(rule))
        x = a[1] + p[1]*v + p[2]*w
        shape = [1-p[1]-p[2], p[1], p[2]]
        S += jac*weight .* (shape * triangle_potential(x,b)')
    end
    return S
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
a = ([0.,0.,0.], [1.,0.,0.], [0.,1.,0.])
cases = (
    ("self", a),
    ("shared_edge", (a[1], a[2], [0.,0.,1.])),
    ("shared_vertex", (a[1], [-1.,0.,0.], [0.,-1.,0.])),
    ("near_parallel", map(v -> v+[0.,0.,0.02], a)),
    ("far", map(v -> v+[0.,0.,5.], a)),
)
println("case,order,relative_frobenius_error,median_ms")
for (name, b) in cases
    ref = name == "self" ? self_facet_matrix(a; rtol=2e-6) :
          facet_facet_matrix(a,b; rtol=2e-6)
    for order in (2, 5, 8, 12, 15)
        result = semianalytic_ss(a,b,order)
        ms = 1000median([@elapsed semianalytic_ss(a,b,order) for _ in 1:9])
        @printf("%s,%d,%.6g,%.6g\n", name, order, norm(result-ref)/norm(ref), ms)
    end
end
end
