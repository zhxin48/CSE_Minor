include("benchmark_ss_mesh_dispatch.jl")

const BLOCK_TOL=1e-6
const ENTRY_TOL=2e-6

function differences(S,R)
    return norm(S-R)/norm(R),maximum(abs,(S-R)./R)
end
passes(d)=d[1]<=BLOCK_TOL && d[2]<=ENTRY_TOL

function aabb_ratio(a,b)
    lo(x,k)=minimum(p[k] for p in x)
    hi(x,k)=maximum(p[k] for p in x)
    d=norm([max(0.,lo(a,k)-hi(b,k),lo(b,k)-hi(a,k)) for k in 1:3])
    diameter(x)=maximum(norm(p-q) for p in x for q in x)
    return d/max(diameter(a),diameter(b))
end

function run_near()
    nodes,elements=load_mesh()
    faces=face_records(nodes,elements)
    pairs=[(i,j,classify_pair(faces[i],faces[j],i==j)) for i in eachindex(faces) for j in i:length(faces)]
    near=[(i,j) for (i,j,m) in pairs if m===:hybrid15]
    println("near pairs: ",length(near))
    a,b=faces[near[1][1]].points,faces[near[1][2]].points
    for order in (5,8,15)
        semianalytic_ss(a,b,order)
    end
    hybrid_adaptive(a,b;rtol=2e-7,atol=1e-13)
    rows=NamedTuple[]
    dir=joinpath(@__DIR__,"..","..","data")
    open(joinpath(dir,"ss_near_orders.csv"),"w") do io
        println(io,"i,j,shared,aabb,aspect,e5,m5,e8,m8,e15,m15,d58,w58,t5_ms,t8_ms,t15_ms,ref_est")
        for (i,j) in near
            fa,fb=faces[i],faces[j]
            a,b=fa.points,fb.points
            R,estimate=hybrid_adaptive(a,b;rtol=2e-7,atol=1e-13,maxevals=100_000)
            t5=@elapsed S5=semianalytic_ss(a,b,5)
            t8=@elapsed S8=semianalytic_ss(a,b,8)
            t15=@elapsed S15=semianalytic_ss(a,b,15)
            d5,d8,d15=map(S->differences(S,R),(S5,S8,S15))
            d58=differences(S5,S8)
            shared=length(intersect(fa.ids,fb.ids))
            gap=aabb_ratio(a,b)
            aspect=min(aspect_quality(a),aspect_quality(b))
            push!(rows,(;i,j,shared,gap,aspect,d5,d8,d15,d58,t5,t8,t15))
            println(io,join((i,j,shared,gap,aspect,d5...,d8...,d15...,d58...,
                             1000t5,1000t8,1000t15,estimate/norm(R)),','))
        end
    end
    println("pass counts 5/8/15: ",map(k->count(r->passes(getproperty(r,k)),rows),(:d5,:d8,:d15)))
    println("baseline 15 seconds: ",sum(r.t15 for r in rows))
    for shared in 0:2
        group=filter(r->r.shared==shared,rows)
        println("shared=",shared," count=",length(group)," pass 8=",count(r->passes(r.d8),group))
    end
    for threshold in (0.25,0.5,1.0,2.0,4.0)
        selected(r)=r.d58[1]<=threshold*BLOCK_TOL && r.d58[2]<=threshold*ENTRY_TOL
        chosen=filter(selected,rows)
        failures=count(r->!passes(r.d8),chosen)
        seconds=sum(r.t5+r.t8+(selected(r) ? 0. : r.t15) for r in rows)
        @printf("agreement %g: use8=%d false_accept=%d near_s=%.5f\n",threshold,length(chosen),failures,seconds)
    end
    for threshold in (0.05,0.10,0.15,0.2,0.25,0.3)
        selected(r)=r.shared==0 && r.gap>=threshold
        chosen=filter(selected,rows)
        failures=count(r->!passes(r.d8),chosen)
        seconds=sum(selected(r) ? r.t8 : r.t15 for r in rows)
        @printf("aabb %g: use8=%d false_accept=%d near_s=%.5f\n",threshold,length(chosen),failures,seconds)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && run_near()
