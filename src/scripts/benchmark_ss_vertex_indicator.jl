include("benchmark_ss_near_orders.jl")

function indicator_rows(nodes,elements)
    faces=face_records(nodes,elements)
    rows=NamedTuple[]
    for i in eachindex(faces),j in i+1:length(faces)
        a,b=faces[i],faces[j]
        shared=intersect(a.ids,b.ids)
        length(shared)==1 || continue
        classify_pair(a,b,false)===:hybrid15 || continue
        x,y=a.points,b.points
        P=x[findfirst(==(only(shared)),a.ids)]
        angle=minimum(1-dot(u-P,v-P)/(norm(u-P)*norm(v-P))
                      for u in x for v in y if u!=P && v!=P)
        aspect=min(aspect_quality(x),aspect_quality(y))
        S=semianalytic_ss(x,y,15)
        elapsed=@elapsed begin
            Q=semianalytic_ss(x,y,8)
            d8=differences(Q,S)
        end
        time12=@elapsed begin
            T=semianalytic_ss(x,y,12)
            d12=differences(T,S)
        end
        R,estimate=hybrid_adaptive(x,y;rtol=2e-8,atol=1e-14,maxevals=100_000)
        truth=differences(S,R)
        push!(rows,(;i,j,angle,aspect,d8=max(d8[1]/BLOCK_TOL,d8[2]/ENTRY_TOL),
                   d12=max(d12[1]/BLOCK_TOL,d12[2]/ENTRY_TOL),
                   elapsed,time12,truth,estimate=estimate/norm(R)))
    end
    return faces,rows
end

function summarize(rows,f)
    result=zeros(Int,4)
    for r in rows
        bad=!passes(r.truth)
        flag=f(r)
        result[bad ? (flag ? 1 : 2) : (flag ? 3 : 4)] += 1
    end
    return Tuple(result)
end

# Cheap prefilter using the aperture between rays at the common vertex.
function fit_threshold(rows)
    bad=filter(r->!passes(r.truth),rows)
    return (angle=maximum(r.angle for r in bad),indicator=minimum(r.d8 for r in bad),
            indicator12=minimum(r.d12 for r in bad))
end

function print_validation(name,rows,threshold)
    println(name," pairs=",length(rows)," reference_estimate_max=",maximum(r.estimate for r in rows))
    for (key,f) in (
        ("geometry",r->r.angle<=threshold.angle),
        ("8-vs-15",r->r.d8>=threshold.indicator),
        ("12-vs-15",r->r.d12>=threshold.indicator12),
        ("geometry-and-8",r->r.angle<=threshold.angle && r.d8>=threshold.indicator),
    )
        @printf("%s %s TP/FN/FP/TN=%s\n",name,key,string(summarize(rows,f)))
    end
end

function run()
    nodes,elements=load_mesh()
    _,train=indicator_rows(nodes,elements)
    threshold=fit_threshold(train)
    println("trained thresholds=",threshold)
    print_validation("train",train,threshold)
    # Different topology and geometry, with a shear that preserves the bed planes.
    n,e=structured_box_mesh(3,2,2;lx=1.2,ly=0.8,lz=0.24)
    n[:,1] .+= 0.21 .* n[:,2] .+ 0.18 .* n[:,3]
    faces,test=indicator_rows(n,e)
    print_validation("held-out",test,threshold)
    return n,e,faces,test,threshold
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && run()
