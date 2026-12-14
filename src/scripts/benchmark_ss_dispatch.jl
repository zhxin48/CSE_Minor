include("benchmark_coplanar_stable_moments.jl")

function product_block(a,b,order)
    rule=QuadratureRule{RefTriangle}(order)
    function samples(face)
        p,q,r=face
        e,f=q-p,r-p
        jac=norm(cross(e,f))
        [(p+t[1]*e+t[2]*f,[1-t[1]-t[2],t[1],t[2]],jac*w)
         for (t,w) in zip(Ferrite.getpoints(rule),Ferrite.getweights(rule))]
    end
    S=zeros(3,3)
    for (x,p,w) in samples(a),(y,q,v) in samples(b)
        d=norm(x-y)
        d>0 || return fill(NaN,3,3)
        S += (w*v/d).*(p*q')
    end
    return S
end

function separation_ratio(a,b)
    ca,cb=sum(a)/3,sum(b)/3
    ra,rb=maximum(norm(x-ca) for x in a),maximum(norm(y-cb) for y in b)
    return max(0.,norm(ca-cb)-ra-rb)/max(ra,rb)
end

function aspect_quality(a)
    longest=maximum(norm(x-y) for x in a for y in a)
    return norm(cross(a[2]-a[1],a[3]-a[1]))/longest^2
end

function choose_test_method(a,b,kind)
    kind===:self && return "closed"
    if kind===:coplanar && min(aspect_quality(a),aspect_quality(b))>=0.15
        return "closed"
    end
    ratio=separation_ratio(a,b)
    ratio>=3 && return "product-5"
    ratio>=0.3 && return "hybrid-8"
    return min(aspect_quality(a),aspect_quality(b))<0.15 ?
        "hybrid-adaptive" : "hybrid-15"
end

function dispatch_cases()
    a=([0.,0.,0.],[1.,0.,0.],[0.,1.,0.])
    slender=([0.,0.,0.],[1.,0.,0.],[0.2,0.07,0.])
    move(a,t)=map(x->x+t,a)
    coplanar=([0.,1.,0.],[1.,0.,0.],[1.4,0.8,0.])
    planar_a=map(x->x[1:2],a)
    planar_b=map(x->x[1:2],coplanar)
    fixtures=Tuple{String,typeof(a),typeof(a),Symbol,Any}[]
    push!(fixtures,("self",a,a,:self,()->closed_p1_self(a)))
    push!(fixtures,("coplanar-edge",a,coplanar,:coplanar,
        ()->direct_coplanar(planar_a,planar_b;boundary=series_boundary)))
    push!(fixtures,("angled-edge",a,(a[1],a[2],[0.,0.,1.]),:ordinary,nothing))
    for h in (0.02,0.2,1.,2.,3.,5.)
        push!(fixtures,("parallel-$h",a,move(a,[0.,0.,h]),:ordinary,nothing))
    end
    for (name,A,B) in (
        ("offset-slender-near",slender,move(slender,[0.3,0.01,0.02])),
        ("offset-slender-mid",slender,move(slender,[0.3,0.01,1.8])),
        ("offset-slender-far",slender,move(slender,[0.3,0.01,4.])),
        ("skew-mid",a,([0.3,0.1,1.4],[1.2,0.2,1.55],[0.4,0.9,1.75])),
        ("skew-far",a,([0.3,0.1,3.8],[1.2,0.2,3.95],[0.4,0.9,4.15])),
        ("unequal-far",a,move(map(x->0.15x,a),[-0.4,0.2,3.5])),
    )
        push!(fixtures,(name,A,B,:ordinary,nothing))
    end
    return fixtures
end

function run_dispatch()
    println("case,ratio,reference_crosscheck,method,frobenius_error,max_entry_error,ms")
    total,adaptive_total,worst,worst_entry=0.,0.,0.,0.
    for (name,a,b,kind,special) in dispatch_cases()
        ratio=separation_ratio(a,b)
        reference,_=hybrid_adaptive(a,b;rtol=2e-8,atol=1e-12,maxevals=300_000)
        check,_=hybrid_adaptive(a,b;rtol=2e-7,atol=1e-11,maxevals=300_000)
        crosscheck=norm(reference-check)/norm(reference)
        methods=Tuple{String,Any}[]
        special===nothing || push!(methods,("closed",special))
        for order in (2,5,8)
            kind===:self || push!(methods,("product-$order",()->product_block(a,b,order)))
        end
        for order in (5,8,15)
            push!(methods,("hybrid-$order",()->semianalytic_ss(a,b,order)))
        end
        push!(methods,("hybrid-adaptive",()->first(hybrid_adaptive(a,b;rtol=1e-5))))
        selected=choose_test_method(a,b,kind)
        for (method,kernel) in methods
            S=kernel()
            error=norm(S-reference)/norm(reference)
            entry=maximum(abs,(S-reference)./reference)
            elapsed=sample(kernel)
            if method==selected
                total+=elapsed
                worst=max(worst,error)
                worst_entry=max(worst_entry,entry)
            end
            method=="hybrid-adaptive" && (adaptive_total+=elapsed)
            @printf("%s,%.5g,%.6g,%s,%.6g,%.6g,%.6g\n",name,ratio,crosscheck,method,
                    error,entry,elapsed)
        end
    end
    @printf("dispatch_sum_ms=%.6g all_adaptive_sum_ms=%.6g max_frobenius=%.6g max_entry=%.6g\n",
            total,adaptive_total,worst,worst_entry)
    @assert worst<=1e-6 && worst_entry<=2e-6
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && run_dispatch()
