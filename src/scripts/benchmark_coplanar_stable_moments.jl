include("benchmark_coplanar_direct_coefficients.jl")

# For a short edge write t=(1+u)/2. Its squared distance divided by
# the midpoint squared distance is 1+α*u+β*u². Expand the inverse square
# root and integrate each monomial exactly on [-1,1].
function series_moments(p,q)
    m=(p+q)/2
    d=(q-p)/2
    radius2=dot(m,m)
    α=2dot(m,d)/radius2
    β=dot(d,d)/radius2
    ρ=abs(α)+β
    ρ<=0.2 || return boundary_moments([p;0.],[q;0.])
    moments=zeros(5)
    old,coefficient=0.0,1.0
    for n in 0:56
        for k in 0:4
            for l in mod(n,2):2:k
                moments[k+1] += coefficient*binomial(k,l)/(2^k*(n+l+1))
            end
        end
        old,coefficient=coefficient,-((n+0.5)*α*coefficient+n*β*old)/(n+1)
    end
    return moments/sqrt(radius2)
end

function series_boundary(a,b,regions;flux_tol=1e-12)
    A,B=bary_map(a),bary_map(b)
    result=zeros(9)
    for (cell,records) in regions,i in eachindex(cell)
        p,q=cell[i],cell[mod1(i+1,length(cell))]
        flux=det2(p,q)
        abs(flux)>flux_tol && norm(q-p)>1e-10 || continue
        samples=zeros(5,9)
        for (j,t) in enumerate(POLY_POINTS)
            radial_density!(samples,j,records,(1-t)*p[1]+t*q[1],
                            (1-t)*p[2]+t*q[2],A,B,flux)
        end
        result+=samples'*(POLY_INV'*series_moments(p,q))
    end
    return reshape(result,3,3)
end

function run_stable()
    # Check the series directly against extended-precision endpoint moments.
    for L in (1e-8,1e-5,0.01,0.1)
        p,q=[1.,0.3],[1.0+L,0.3-L]
        ref=setprecision(BigFloat,256) do
            Float64.(boundary_moments(BigFloat.([p;0.]),BigFloat.([q;0.])))
        end
        @assert isapprox(series_moments(p,q),ref;rtol=5e-13)
    end
    a=([0.,0.],[1.,0.],[0.,1.])
    embed(t)=map(p->[p;0.],t)
    println("case,relative_reference,reciprocity,scale_check,series_ms,protected_direct_ms")
    for (name,v) in (("asymmetric",[1.4,0.8]),("slender",[0.62,0.43]),
                     ("offset-slender",[0.85,0.16]),("thin-1e-3",[0.47,0.531]),
                     ("thin-1e-5",[0.47,0.53001]))
        b=([0.,1.],[1.,0.],v)
        run(a,b)=direct_coplanar(a,b;boundary=series_boundary)
        S=run(a,b)
        ref,_=hybrid_adaptive(embed(a),embed(b);rtol=2e-8,atol=1e-13)
        @printf("%s,%.8g,%.8g,%.8g,%.8g,%.8g\n",name,norm(S-ref)/norm(ref),
                norm(S-run(b,a)')/norm(S),
                maximum(norm(S-run(map(x->s*x,a),map(x->s*x,b))/s^3)/norm(S) for s in (1e-5,1e5)),
                sample(()->run(a,b)),sample(()->direct_coplanar(a,b)))
    end
    println("thin flux sweep: threshold,forward_error,reverse_error,reciprocity")
    b=([0.,1.],[1.,0.],[0.47,0.53001])
    ref,_=hybrid_adaptive(embed(a),embed(b);rtol=2e-8,atol=1e-13)
    for tol in (1e-10,1e-12,1e-14)
        kernel=(a,b,r)->series_boundary(a,b,r;flux_tol=tol)
        S=direct_coplanar(a,b;boundary=kernel)
        T=direct_coplanar(b,a;boundary=kernel)'
        @printf("%.0e,%.8g,%.8g,%.8g\n",tol,norm(S-ref)/norm(ref),norm(T-ref)/norm(ref),norm(S-T)/norm(ref))
    end
    println("thin geometry sweep: threshold,forward_error,reverse_error,reciprocity")
    for tol in (1e-8,1e-10,1e-12,1e-14)
        S=direct_coplanar(a,b;boundary=series_boundary,geometry_tol=tol)
        T=direct_coplanar(b,a;boundary=series_boundary,geometry_tol=tol)'
        @printf("%.0e,%.8g,%.8g,%.8g\n",tol,norm(S-ref)/norm(ref),norm(T-ref)/norm(ref),norm(S-T)/norm(ref))
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && run_stable()
