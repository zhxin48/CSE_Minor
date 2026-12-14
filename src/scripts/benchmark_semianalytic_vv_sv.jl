isdefined(@__MODULE__, :closed_p1_self) || include("benchmark_closed_p1_self.jl")
isdefined(@__MODULE__, :tet_facets) || include(joinpath(@__DIR__, "..", "stiffness.jl"))

triangle(facet) = facet[1:3]

function integrate_outer(f, face, order)
    sum(f(x,phi)*w for (x,phi,w) in outer_samples(face,order))
end

function outer_samples(face,order)
    rule=QuadratureRule{RefTriangle}(order<=8 ? :dunavant : :gaussjacobi,order)
    a,b,c=face
    e,f=b-a,c-a
    jac=norm(cross(e,f))
    return [(a+p[1]*e+p[2]*f,[1-p[1]-p[2],p[1],p[2]],jac*w)
            for (p,w) in zip(Ferrite.getpoints(rule),Ferrite.getweights(rule))]
end

function sv_hybrid(face,tet,order)
    facets=tet_facets(tet...)
    return integrate_outer(face,order) do x,phi
        potential=sum(dot(n,p-x)*sum(triangle_potential(x,(p,q,r)))
                      for (p,q,r,n) in facets)
        (potential/2).*phi
    end
end

function sv_reference(face,tet;rtol,atol=1e-10)
    return sum(facet_facet_sv_vector(face,(p,q,r),n;rtol,atol)
               for (p,q,r,n) in tet_facets(tet...))/2
end

function vv_hybrid(tet_a,tet_b,order)
    outer=tet_facets(tet_a...)
    inner=tet_facets(tet_b...)
    total=0.
    for (a,b,c,na) in outer
        total += integrate_outer((a,b,c),order) do x,_
            sum(begin
                distance=dot(nb,x-p)
                iszero(distance) ? 0.0 :
                    distance*dot([dot(na,x-y) for y in (p,q,r)],
                                 triangle_potential(x,(p,q,r)))
            end for (p,q,r,nb) in inner)
        end
    end
    return -total/6
end

function comparison_row(case,block,label,f,reference)
    val=f()
    ms=1000median([@elapsed f() for _ in 1:5])
    @printf("%s,%s,%s,%.8g,%.8g\n",case,block,label,norm(val-reference)/norm(reference),ms)
end

function main()
    a=([0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.])
    face=a[1:3]
    touch=(a[1],a[3],a[2],[0.,0.,-1.])
    near=map(x->x+[0.,0.,-0.01],touch)
    far=map(x->x+[0.,0.,-5.0],touch)
    println("case,block,method,relative_error,median_ms")
    for (name,b) in (("self",a),("shared-face",touch),("gap-0.01",near),("far",far))
        sv=sv_reference(face,b;rtol=2e-6)
        vv=tet_tet_integral_facets(a,b;rtol=2e-6,atol=1e-10)
        println(name," reference VV=",vv," SV=",sv)
        if name=="far"
            direct=tet_tet_integral_num(a,b;rtol=2e-7,atol=1e-11)
            @printf("far direct-VV reference difference=%.8g\n",abs(vv-direct)/abs(direct))
            comparison_row(name,"VV","direct-6D",()->tet_tet_integral_num(a,b;rtol=1e-4,atol=1e-8),direct)
            vv=direct
        end
        comparison_row(name,"SV","Euler-4D",()->sv_reference(face,b;rtol=1e-4,atol=1e-8),sv)
        comparison_row(name,"VV","Euler-4D",()->tet_tet_integral_facets(a,b;rtol=1e-4,atol=1e-8),vv)
        for order in (5,8,15)
            comparison_row(name,"SV","hybrid-$order",()->sv_hybrid(face,b,order),sv)
            comparison_row(name,"VV","hybrid-$order",()->vv_hybrid(a,b,order),vv)
        end
        @assert norm(sv_hybrid(face,b,15)-sv)/norm(sv)<1e-3
        @assert abs(vv_hybrid(a,b,15)-vv)/abs(vv)<1e-3
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && main()
