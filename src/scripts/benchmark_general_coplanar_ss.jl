include("benchmark_closed_shared_edge.jl")

det2(a,b) = a[1]*b[2]-a[2]*b[1]

function clip_halfplane(poly, normal, offset)
    out = Vector{Float64}[]
    for i in eachindex(poly)
        p,q = poly[i],poly[mod1(i+1,length(poly))]
        a,b = dot(normal,p)-offset,dot(normal,q)-offset
        a <= 0 && push!(out,p)
        (a < 0 < b || b < 0 < a) && push!(out,p+(a/(a-b))*(q-p))
    end
    return out
end

function halfplanes(triangle)
    [begin
        p,q = triangle[i],triangle[mod1(i+1,3)]
        d=q-p
        n=[d[2],-d[1]]/norm(d)
        (n,dot(n,p))
    end for i in 1:3]
end

function difference_cells(a,b,ha,hb)
    differences=[p-q for p in a for q in b]
    lo,hi = reduce((p,q)->min.(p,q),differences),reduce((p,q)->max.(p,q),differences)
    cells=[[lo,[hi[1],lo[2]],hi,[lo[1],hi[2]]]]
    lines=vcat([(n,c-dot(n,p)) for (n,c) in ha for p in b],
               [(n,dot(n,p)-c) for (n,c) in hb for p in a])
    for (n,c) in lines
        next=typeof(cells)()
        for cell in cells
            distances=[dot(n,p)-c for p in cell]
            if minimum(distances)<-1e-12 && maximum(distances)>1e-12
                push!(next,clip_halfplane(cell,n,c),clip_halfplane(cell,-n,-c))
            else
                push!(next,cell)
            end
        end
        cells=next
    end
    return cells
end

# The overlap polygon vertices are affine functions of the difference
# within one cell. Construct each from its two active constraint lines.
function affine_overlap(ha,hb,s)
    planes=vcat([(n,c,zeros(2)) for (n,c) in ha],[(n,c,n) for (n,c) in hb])
    records=Tuple{Vector{Float64},Matrix{Float64}}[]
    points=Vector{Float64}[]
    for i in 1:5,j in i+1:6
        n,c,d=planes[i]
        m,e,f=planes[j]
        abs(det2(n,m))>1e-12 || continue
        inverse=inv(vcat(n',m'))
        origin=inverse*[c,e]
        slope=inverse*vcat(d',f')
        x=origin+slope*s
        all(dot(k,x)<=v+dot(w,s)+1e-10 for (k,v,w) in planes) || continue
        any(norm(x-y)<1e-10 for y in points) && continue
        push!(records,(origin,slope))
        push!(points,x)
    end
    length(points)<3 && return empty!(records)
    center=sum(points)/length(points)
    return records[sortperm([atan((p-center)[2],(p-center)[1]) for p in points])]
end

bary_map(a)=inv(hcat(([1.;x] for x in a)...))

# Signed fan preserves the polynomial extension outside the active cell.
function overlap_polynomial(records,s,A,B)
    vertices=[p+M*s for (p,M) in records]
    S=zeros(3,3)
    for j in 2:length(vertices)-1
        a,b,c=vertices[1],vertices[j],vertices[j+1]
        area=det2(b-a,c-a)/2
        for x in ((4a+b+c)/6,(a+4b+c)/6,(a+b+4c)/6)
            S += (area/3) .* ((A*[1.;x])*(B*[1.;x-s])')
        end
    end
    return vec(S)
end

function closed_coplanar(a,b)
    ha,hb=halfplanes(a),halfplanes(b)
    A,B=bary_map(a),bary_map(b)
    result=zeros(9)
    for cell in difference_cells(a,b,ha,hb)
        records=affine_overlap(ha,hb,sum(cell)/length(cell))
        isempty(records) && continue
        for i in eachindex(cell)
            p,q=cell[i],cell[mod1(i+1,length(cell))]
            flux=det2(p,q)
            abs(flux)>1e-12 || continue
            # Nearly coincident endpoints otherwise cause moment cancellation.
            norm(q-p)>1e-10 || continue
            samples=zeros(5,9)
            for (j,t) in enumerate(POLY_POINTS)
                edge=(1-t)*p+t*q
                for (r,w) in zip(POLY_POINTS,HOMOGENEOUS_WEIGHTS)
                    samples[j,:] .+= (flux*w) .* overlap_polynomial(records,r*edge,A,B)
                end
            end
            result += (POLY_INV*samples)'*boundary_moments([p;0.],[q;0.])
        end
    end
    return reshape(result,3,3)
end

function run_general_coplanar()
    a=([0.,0.],[1.,0.],[0.,1.])
    embed(t)=map(p->[p;0.],t)
    println("case,method,relative_frobenius,max_abs_entry,max_rel_entry,median_ms")
    for (name,vertex) in (("square",[1.,1.]),("asymmetric",[1.4,0.8]),
                          ("slender",[0.62,0.43]))
        b=([0.,1.],[1.,0.],vertex)
        closed=()->closed_coplanar(a,b)
        hybrid=()->semianalytic_ss(embed(a),embed(b),15)
        ref=facet_facet_matrix(embed(a),embed(b);rtol=2e-6,atol=1e-10)
        S=closed()
        @assert norm(S-ref)/norm(ref)<1e-4 (name,S,ref)
        @assert isapprox(closed_coplanar(b,a),S';rtol=1e-6)
        record(name,"closed-with-geometry",closed,ref;batch=3)
        record(name,"semi-analytic-15",hybrid,ref;batch=10)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && run_general_coplanar()
