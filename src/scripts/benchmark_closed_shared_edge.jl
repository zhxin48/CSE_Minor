include("benchmark_closed_p1_self.jl")

# A is the lower-left half of the unit square. B=1-A uses the reflected
# vertex order. With y=1-z, s=x+z and R=s-1, the overlap density is a
# degree-four polynomial on each of four triangles in the sum domain.
const SQUARE_A = ([0.,0.,0.], [1.,0.,0.], [0.,1.,0.])
const SQUARE_B = ([1.,1.,0.], [0.,1.,0.], [1.,0.,0.])
const SHARED_EDGE_REGIONS = (
    ((0,0),(1,0),(0,1), (1,1,1,1), (0,0,0,0)),
    ((1,1),(0,1),(1,0), (1,1,1,0), (1,0,0,0)),
    ((1,0),(2,0),(1,1), (1,0,1,0), (1,0,1,0)),
    ((0,1),(1,1),(0,2), (1,1,0,0), (1,1,0,0)),
)
const POLY_POINTS = (0.,0.25,0.5,0.75,1.)
const POLY_INV = inv([t^k for t in POLY_POINTS, k in 0:4])
const HOMOGENEOUS_WEIGHTS = vec([1/(k+1) for k in 0:4]' * POLY_INV)
const BARY_X = [-1.,1.,0.]
const BARY_Y = [-1.,0.,1.]

function sum_density(s, upper, lower)
    sx, sy = s
    result = zeros(3,3)
    for (limit, flags, orientation) in ((1.,upper,1.),(sx+sy-1,lower,-1.))
        for ((dx,dy), flag, sign) in zip(((0.,0.),(sx,0.),(0.,sy),(sx,sy)),
                                        flags,(1.,-1.,-1.,1.))
            flag == 0 && continue
            u = limit-dx-dy
            p = [1-dx-dy,dx,dy]
            q = [1-sx-sy+dx+dy,sx-dx,sy-dy]
            g = BARY_X+BARY_Y
            result += orientation*sign .* (
                u^2/2 .* (p*q') + u^3/6 .* (g*q'-p*g') -
                u^4/12 .* (BARY_X*BARY_X'+BARY_Y*BARY_Y') -
                u^4/24 .* (BARY_X*BARY_Y'+BARY_Y*BARY_X'))
        end
    end
    return result
end

# Moments of t^k/|a+t(b-a)|. Project onto the edge and apply the primitive
# recurrence for powers of arclength divided by hypot(arclength,height).
function boundary_moments(a,b)
    d = b-a
    L = norm(d)
    s = dot(a,d)/L
    h = norm(cross(a,d))/L
    e = s+L
    r0,r1 = hypot(s,h),hypot(e,h)
    m = [asinh(e/h)-asinh(s/h),r1-r0,0.,0.,0.]
    for k in 2:4
        m[k+1] = (e^(k-1)*r1-s^(k-1)*r0-(k-1)*h^2*m[k-1])/k
    end
    return [sum(binomial(k,j)*(-s)^(k-j)*m[j+1] for j in 0:k)/L^(k+1) for k in 0:4]
end

# The polynomial densities depend only on the reference split, so compute
# their Euler-weighted boundary coefficients once.
function reference_boundary()
    records = Tuple{Vector{Float64},Vector{Float64},Matrix{Float64}}[]
    center = [1.,1.]
    for (v1,v2,v3,upper,lower) in SHARED_EDGE_REGIONS
        for (u,v) in ((v1,v2),(v2,v3),(v3,v1))
            a,b = collect(u)-center,collect(v)-center
            flux = a[1]*b[2]-a[2]*b[1]
            iszero(flux) && continue
            samples = zeros(5,9)
            for (i,t) in enumerate(POLY_POINTS)
                edge = (1-t)*a+t*b
                for (r,wr) in zip(POLY_POINTS,HOMOGENEOUS_WEIGHTS)
                    samples[i,:] .+= (flux*wr) .* vec(sum_density(center+r*edge,upper,lower))
                end
            end
            push!(records,(a,b,POLY_INV*samples))
        end
    end
    return records
end
const REFERENCE_BOUNDARY = reference_boundary()

function closed_parallelogram_shared_edge(face)
    e,f = face[2]-face[1],face[3]-face[1]
    jac = norm(cross(e,f))
    jac > 0 || throw(ArgumentError("nondegenerate triangle required"))
    physical(v) = v[1]*e+v[2]*f
    result = zeros(9)
    for (a,b,coefficients) in REFERENCE_BOUNDARY
        result += coefficients' * boundary_moments(physical(a),physical(b))
    end
    return reshape(jac^2 .* result,3,3)
end

function run_shared_edge()
    ref = facet_facet_matrix(SQUARE_A,SQUARE_B;rtol=2e-6,atol=1e-10)
    closed = () -> closed_parallelogram_shared_edge(SQUARE_A)
    S = closed()
    @assert norm(S-ref)/norm(ref) < 1e-4
    @assert isapprox(S,S';rtol=1e-11)
    println("case,method,relative_frobenius,max_abs_entry,max_rel_entry,median_ms")
    record("square","closed",closed,ref;batch=20)
    record("square","semi-analytic-15",()->semianalytic_ss(SQUARE_A,SQUARE_B,15),ref;batch=20)
    record("square","4D-HCubature",()->facet_facet_matrix(SQUARE_A,SQUARE_B;
           rtol=1e-4,atol=1e-9,maxevals=100_000),ref)
    a = ([0.,0.,0.],[1.,0.1,0.2],[0.2,0.6,0.5])
    center2 = a[2]+a[3]
    b = map(x -> center2-x,a)
    ref = facet_facet_matrix(a,b;rtol=2e-6,atol=1e-10)
    closed = () -> closed_parallelogram_shared_edge(a)
    @assert norm(closed()-ref)/norm(ref) < 1e-4
    @assert isapprox(closed_parallelogram_shared_edge(map(x -> 2x,a)),8closed();rtol=1e-11)
    record("oblique","closed",closed,ref;batch=20)
    record("oblique","semi-analytic-15",()->semianalytic_ss(a,b,15),ref;batch=20)
end
abspath(PROGRAM_FILE) == abspath(@__FILE__) && run_shared_edge()
