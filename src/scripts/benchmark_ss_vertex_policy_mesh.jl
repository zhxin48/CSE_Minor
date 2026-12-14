include("benchmark_ss_vertex_indicator.jl")

function run_policy_mesh()
    nodes,_,faces,test,threshold=run()
    pairs=[(i,j,classify_pair(faces[i],faces[j],i==j)) for i in eachindex(faces) for j in i:length(faces)]
    cache=[outer_samples(f.points,5) for f in faces]
    # 8-vs-15 is the predeclared mesh policy; alternatives are diagnostics.
    classify(row)=row.d8>=threshold.indicator
    flags=Set((r.i,r.j) for r in test if classify(r))
    changed=[(i,j,(i,j) in flags ? :split15 : method) for (i,j,method) in pairs]
    warm=[first(filter(p->p[3]===m,changed)) for m in unique(last.(changed))]
    assemble_ss(nodes,faces,warm;cache)
    assemble_ss(nodes,faces,warm;audit=true)
    A,at,as=assemble_ss(nodes,faces,pairs;cache)
    B,bt,bs=assemble_ss(nodes,faces,changed;cache)
    R,rt,rs=assemble_ss(nodes,faces,pairs;audit=true)
    println("held-out faces=",length(faces)," SS pairs=",length(pairs))
    @printf("baseline %.6g s, selected %.6g s, all-adaptive %.6g s, errors %.6g / %.6g\n",
            sum(values(at))+as,sum(values(bt))+bs,sum(values(rt))+rs,
            norm(A-R)/norm(R),norm(B-R)/norm(R))
    @printf("additional order-8 indicator seconds (order 15 reusable): %.6g\n",sum(r.elapsed for r in test))
    fixed_fail=0
    for r in test
        classify(r) || continue
        a,b=faces[r.i].points,faces[r.j].points
        ref,_=hybrid_adaptive(a,b;rtol=2e-8,atol=1e-14)
        fixed_fail+=!passes(differences(hybrid_subdivision(a,b,1,15),ref))
    end
    println("flagged pairs still outside tolerance after subdivision=",fixed_fail)
end
run_policy_mesh()
