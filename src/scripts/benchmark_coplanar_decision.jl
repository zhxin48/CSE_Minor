include("benchmark_general_coplanar_ss.jl")

function prepare_polynomials(a,b; geometry_tol=1e-10)
    ha,hb=halfplanes(a),halfplanes(b)
    planes=vcat([(n,c,zeros(2)) for (n,c) in ha],[(n,c,n) for (n,c) in hb])
    candidates=Tuple{Vector{Float64},Matrix{Float64}}[]
    for i in 1:5,j in i+1:6
        n,c,d=planes[i]
        m,e,f=planes[j]
        abs(det2(n,m))>1e-12 || continue
        inverse=inv(vcat(n',m'))
        push!(candidates,(inverse*[c,e],inverse*vcat(d',f')))
    end
    regions = Tuple{Vector{Vector{Float64}},Vector{Tuple{Vector{Float64},Matrix{Float64}}}}[]
    for cell in difference_cells(a,b,ha,hb)
        s=sum(cell)/length(cell)
        records=eltype(candidates)[]
        points=Vector{Float64}[]
        for (p,M) in candidates
            x=p+M*s
            all(dot(n,x)<=c+dot(d,s)+geometry_tol for (n,c,d) in planes) || continue
            any(norm(x-y)<geometry_tol for y in points) && continue
            push!(points,x)
            push!(records,(p,M))
        end
        length(points)>=3 || continue
        center=sum(points)/length(points)
        order=sortperm([atan((p-center)[2],(p-center)[1]) for p in points])
        push!(regions,(cell,records[order]))
    end
    return regions
end

function prepare_boundary(a,b,regions)
    A,B=bary_map(a),bary_map(b)
    edges=Tuple{Vector{Float64},Vector{Float64},Matrix{Float64}}[]
    for (cell,records) in regions, i in eachindex(cell)
        p,q=cell[i],cell[mod1(i+1,length(cell))]
        flux=det2(p,q)
        abs(flux)>1e-12 && norm(q-p)>1e-10 || continue
        samples=zeros(5,9)
        for (j,t) in enumerate(POLY_POINTS)
            edge=(1-t)*p+t*q
            for (r,w) in zip(POLY_POINTS,HOMOGENEOUS_WEIGHTS)
                    accumulate_overlap!(samples,j,records,r*edge[1],r*edge[2],A,B,flux*w)
            end
        end
        push!(edges,(p,q,POLY_INV*samples))
    end
    return edges
end

@inline function vertex_at(record,sx,sy)
    p,M=record
    return p[1]+M[1,1]*sx+M[1,2]*sy, p[2]+M[2,1]*sx+M[2,2]*sy
end

function accumulate_overlap!(samples,row,records,sx,sy,A,B,weight)
    ax,ay=vertex_at(records[1],sx,sy)
    for k in 2:length(records)-1
        bx,by=vertex_at(records[k],sx,sy)
        cx,cy=vertex_at(records[k+1],sx,sy)
        factor=weight*((bx-ax)*(cy-ay)-(by-ay)*(cx-ax))/6
        for (x,y) in (((4ax+bx+cx)/6,(4ay+by+cy)/6),
                      ((ax+4bx+cx)/6,(ay+4by+cy)/6),
                      ((ax+bx+4cx)/6,(ay+by+4cy)/6))
            for j in 1:3
                q=B[j,1]+B[j,2]*(x-sx)+B[j,3]*(y-sy)
                for i in 1:3
                    p=A[i,1]+A[i,2]*x+A[i,3]*y
                    samples[row,i+3*(j-1)] += factor*p*q
                end
            end
        end
    end
end

function evaluate_boundary(edges)
    result=zeros(9)
    for (p,q,C) in edges
        result += C'*boundary_moments([p;0.],[q;0.])
    end
    return reshape(result,3,3)
end

# Analytical inner triangle potential, adaptive cubature only on outer face.
function hybrid_adaptive(a,b;rtol,atol=1e-11,maxevals=100_000)
    e=a[2]-a[1]
    f=a[3]-a[2]
    jac=norm(cross(e,f))
    function integrand(uv)
        u,v=uv
        x=a[1]+u*(e+v*f)
        phi=[1-u,u*(1-v),u*v]
        return (jac*u) .* (phi*triangle_potential(x,b)')
    end
    return hcubature(integrand,(0.,0.),(1.,1.);rtol,atol,maxevals)
end

function subdivide_faces(faces)
    mapreduce(vcat,faces) do (a,b,c)
        ab,bc,ca=(a+b)/2,(b+c)/2,(c+a)/2
        [(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)]
    end
end

function hybrid_subdivision(a,b,level,order)
    faces=[a]
    for _ in 1:level
        faces=subdivide_faces(faces)
    end
    r=QuadratureRule{RefTriangle}(order<=8 ? :dunavant : :gaussjacobi,order)
    S=zeros(3,3)
    for (p,q,s) in faces
        e,f=q-p,s-p
        jac=norm(cross(e,f))
        for (z,w) in zip(Ferrite.getpoints(r),Ferrite.getweights(r))
            x=p+z[1]*e+z[2]*f
            S += jac*w .* (tri_barycentric(a...,x)*triangle_potential(x,b)')
        end
    end
    return S
end

function sample(f; repetitions=3)
    f()
    return 1000median([@elapsed(for _ in 1:repetitions; f(); end) for _ in 1:7])/repetitions
end

function main()
    a=([0.,0.],[1.,0.],[0.,1.])
    embed(t)=map(p->[p;0.],t)
    println("case,method,relative_frobenius,max_relative_entry,median_ms")
    for (name,vertex) in (("square",[1.,1.]),("asymmetric",[1.4,0.8]),
                           ("slender",[0.62,0.43]),("offset-slender",[0.85,0.16]))
        b=([0.,1.],[1.,0.],vertex)
        ae,be=embed(a),embed(b)
        reference,estimate=hybrid_adaptive(ae,be;rtol=2e-9,atol=1e-13,maxevals=300_000)
        check,_=hybrid_adaptive(ae,be;rtol=2e-8,atol=1e-12,maxevals=300_000)
        regions=prepare_polynomials(a,b)
        edges=prepare_boundary(a,b,regions)
        closed=()->closed_coplanar(a,b)
        @assert isapprox(evaluate_boundary(edges),closed();rtol=1e-9)
        @printf("%s reference: relative_estimate=%.3g tolerance_crosscheck=%.3g\n",
                name,estimate/norm(reference),norm(check-reference)/norm(reference))
        @printf("%s stages (ms): regions=%d edges=%d partition=%.5g coefficients=%.5g endpoints=%.5g\n",
                name,length(regions),length(edges),sample(()->prepare_polynomials(a,b)),
                sample(()->prepare_boundary(a,b,regions)),sample(()->evaluate_boundary(edges)))
        optimized=()->evaluate_boundary(prepare_boundary(a,b,prepare_polynomials(a,b)))
        methods=(("closed-original",closed),("closed-optimized",optimized),
                 ("fixed-15",()->semianalytic_ss(ae,be,15)),
                 ("split-1-order-15",()->hybrid_subdivision(ae,be,1,15)),
                 ("split-2-order-8",()->hybrid_subdivision(ae,be,2,8)),
                 ("adaptive-1e-4",()->first(hybrid_adaptive(ae,be;rtol=1e-4))),
                 ("adaptive-1e-6",()->first(hybrid_adaptive(ae,be;rtol=1e-6))),
                 ("adaptive-1e-8",()->first(hybrid_adaptive(ae,be;rtol=1e-8))))
        for (label,f) in methods
            value=f()
            delta=value-reference
            @printf("%s,%s,%.8g,%.8g,%.8g\n",name,label,norm(delta)/norm(reference),
                    maximum(abs,delta ./ reference),sample(f))
        end
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && main()
