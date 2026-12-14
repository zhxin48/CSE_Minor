include("benchmark_semianalytic_ss.jl")

# Integrals of 1, t and t^2 over norm(a+t*(b-a)), t in [0,1].
function edge_moments(a, b)
    edge = b-a
    len = norm(edge)
    s = dot(a, edge)/len
    h = norm(cross(a, edge))/len
    e = s+len
    r0, r1 = hypot(s,h), hypot(e,h)
    j0 = asinh(e/h)-asinh(s/h)
    j1 = r1-r0
    j2 = (e*r1-s*r0-h^2*j0)/2
    return j0/len, (j1-s*j0)/len^2, (j2-2s*j1+s^2*j0)/len^3
end

function closed_p1_self(face)
    e, f = face[2]-face[1], face[3]-face[1]
    jac = norm(cross(e,f))
    vertices = (e, f, f-e, -e, -f, e-f)
    # Barycentric differences associated with those six physical vertices.
    differences = ([-1,1,0], [-1,0,1], [0,-1,1], [1,-1,0], [1,0,-1], [0,1,-1])
    S = zeros(3,3)
    for k in 1:6
        l = mod1(k+1, 6)
        j0, j1, j2 = edge_moments(vertices[k], vertices[l])
        pa, pb = max.(differences[k],0), max.(differences[l],0)
        na, nb = max.(-differences[k],0), max.(-differences[l],0)
        dp, dn = pb-pa, nb-na
        for i in 1:3, j in 1:3
            pp = pa[i]*na[j]*j0 + (dp[i]*na[j]+pa[i]*dn[j])*j1 + dp[i]*dn[j]*j2
            pplusn = (pa[i]+na[j])*j0 + (dp[i]+dn[j])*j1
            S[i,j] += pp/30 + pplusn/60 + (1+(i==j))*j0/60
        end
    end
    return (jac^2/2) .* S
end

function record(case, method, f, ref; batch=1)
    S = f()
    ms = 1000median([@elapsed(for _ in 1:batch; f(); end) for _ in 1:7])/batch
    @printf("%s,%s,%.8g,%.8g,%.8g,%.8g\n", case, method,
            norm(S-ref)/norm(ref), maximum(abs, S-ref),
            maximum(abs, (S-ref)./ref), ms)
end

function run_closed_benchmark()
    cases = (
        ("right", ([0.,0.,0.], [1.,0.,0.], [0.,1.,0.])),
        ("oblique", ([1.,2.,3.], [2.,2.2,3.8], [1.4,3.,2.7])),
        ("slender", ([0.,0.,0.], [1.,0.,0.], [0.2,0.05,0.])),
    )
    println("Julia $(VERSION), Ferrite $(pkgversion(Ferrite)), HCubature $(pkgversion(HCubature)), threads $(Threads.nthreads())")
    println("case,method,relative_frobenius,max_abs_entry,max_rel_entry,median_ms")
    for (name, face) in cases
        # Check vertex permutations and the analytical cubic scaling law.
        S = closed_p1_self(face)
        permutation = [3,2,1]
        @assert isapprox(closed_p1_self(face[permutation]), S[permutation,permutation]; rtol=1e-12)
        @assert isapprox(closed_p1_self(map(v -> 2v,face)), 8S; rtol=1e-12)
        ref = self_facet_matrix(face; rtol=1e-5, atol=1e-10)
        record(name, "Duffy-HCubature", () -> self_facet_matrix(face; rtol=1e-4, atol=1e-8), ref)
        record(name, "closed-P1", () -> closed_p1_self(face), ref; batch=200)
        for order in (8,12,15)
            record(name, "analytic-inner-Ferrite-$order",
                   () -> semianalytic_ss(face,face,order), ref; batch=30)
        end
    end
end
abspath(PROGRAM_FILE) == abspath(@__FILE__) && run_closed_benchmark()
