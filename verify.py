#!/usr/bin/env python3
"""Finite checks for the accompanying XXZ and Fermi-Hubbard proof.
Run python3 -B verify.py with SymPy. No data files or network needed.
The occupation, planar, Schur and wire tests adapt the local uniform
Heisenberg verifier. All assertions are exact. These tests do not prove
the analytic error bounds or instantiate an entire QMA reduction.
"""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import itertools as it
import sympy as s

if not __debug__:
    raise RuntimeError("Run without -O so that all assertions execute.")
X, Y, Z = (s.Matrix([[0, 1], [1, 0]]), s.Matrix([[0, -s.I], [s.I, 0]]),
           s.diag(1, -1))
axes = (X, Y, Z)
I = s.eye(2)
kron = s.kronecker_product


def equal(a, b):
    assert a.shape == b.shape
    for e in a - b:
        assert s.expand(e) == 0, s.simplify(e)


def dimer():
    h = 3*kron(Y, Y) + kron(Z, Z)/2 - 2*(kron(I, Z)+kron(Z, I))
    ground = s.Matrix([3, 0, 0, 1])/s.sqrt(10)
    P = ground*ground.H
    D = h + s.Rational(9, 2)*s.eye(4)
    assert D.eigenvals() == {0: 1, 1: 1, 7: 1, 10: 1}
    equal(D*P, s.zeros(4))
    R = (D+P).inv()-P
    left = s.Matrix.hstack(*(kron(a, I)*ground for a in axes))
    right = s.Matrix.hstack(*(kron(I, b)*ground for b in axes))
    expected = s.diag(-s.Rational(3,35), -s.Rational(27,35), s.Rational(9,250))
    equal((left.H*R*right).applyfunc(s.re), expected)
    equal(ground.H*left, s.Matrix([[0, 0, s.Rational(4,5)]]))
    equal(ground.H*right, ground.H*left)
    assert expected.det() > 0
    print("PASS  dimer spectrum, magnetization and all nine response entries")


def schur_series(D, V, W, dim):
    """Invert the high block as a formal power series, to degree two.
    Columns are ordered with the auxiliary vacuum first.
    """
    R = D[dim:, dim:].inv()
    G = [R]
    H = [D, V, W]
    for k in (1, 2):
        G.append(-R*sum((H[j][dim:, dim:]*G[k-j] for j in range(1,k+1)),
                        s.zeros(R.rows)))
    result = []
    for k in range(1, 5):
        S = H[k][:dim, :dim] if k < 3 else s.zeros(dim)
        for i, j in it.product((1,2),repeat=2):
            if 0 <= k-i-j <= 2:
                S -= H[i][:dim, dim:]*G[k-i-j]*H[j][dim:, :dim]
        result.append(S.applyfunc(s.expand))
    return result


def make_system(edges):
    """Explicit matrices for one or two consecutive fourth-order gadgets.
    The tensor order puts all ancillas before the old sites.
    """
    m = len(edges)
    n = 3*m+1
    def op(i, p):
        return kron(s.eye(2**i), p, s.eye(2**(n-1-i)))
    D, V, W = (s.zeros(2**n) for _ in range(3))
    for j, (a,b,c,d,e) in enumerate(edges):
        i = 2*j
        l = 2*m+j
        N = op(i,(I-Z)/2)
        M = op(i+1,(I-Z)/2)
        D += N+M+2*N*M
        V += (a*op(l,X)*op(i,X) + b*op(l,Y)*op(i,Y)
              + d*op(l+1,X)*op(i+1,X) + e*op(l+1,Y)*op(i+1,Y))
        W += (c*op(i,X)*op(i+1,X) + (a*a+b*b+d*d+e*e)*s.eye(2**n)
              - 2*a*b*op(l,Z) - 2*d*e*op(l+1,Z))
    return schur_series(D,V,W,2**(m+1))


def fourth_order():
    a,b,c,d,e = s.symbols("a b c d e", real=True)
    terms = make_system([(a,b,c,d,e)])
    for t in terms[:3]:
        equal(t,s.zeros(4))
    full = ((a*a-b*b)**2 + (d*d-e*e)**2 - c*c/4)*s.eye(4)
    full += kron((a*a+b*b)*I-2*a*b*Z,(d*d+e*e)*I-2*d*e*Z)
    full += 3*a*c*d*kron(X,X)+b*c*e*kron(Y,Y)
    equal(terms[3],full)
    for x,y,z in [(1,2,3),(-7,4,-2),(2,-3,-6),(-2,-3,7)]:
        u=s.sqrt(s.Rational(4*x*y,3*z))
        u1,u2=x/(3*u),y/u
        assert (3*u*u1,u*u2,4*u1*u2)==(x,y,z)
    print("PASS  symbolic fourth-order single edge including all scalar and local terms")
    edges = [(2, -1, 3, 1, 4), (-2, 3, 1, 2, 1)]
    seq=make_system(edges)
    for t in seq[:3]:
        equal(t,s.zeros(8))
    baseline=kron(terms[3].subs(dict(zip((a,b,c,d,e),edges[0]))), I)
    baseline+=kron(I,terms[3].subs(dict(zip((a,b,c,d,e),edges[1]))))
    L=edges[0][3]*X+s.I*edges[0][4]*Y
    M=edges[1][0]*X+s.I*edges[1][1]*Y
    A=L*M+M*L
    extra=L.H*M.H*M*L+M.H*L.H*L*M-A.H*A/2
    assert extra != s.zeros(2)
    equal(seq[3]-baseline,kron(I,extra,I))
    print("PASS  128-dimensional two-edge series, shared-site correction")


def basis():
    u,v=s.Rational(5,4),s.Rational(3,4)
    A=(2+s.I)*s.eye(8)
    for j in range(7):
        f=s.sqrt((7-j)*(j+1))/7
        A[j,j+1]=(u+v)*f
        A[j+1,j]=(u-v)*f
    vecs=[]
    x=s.Symbol('x')
    for j in range(8):
        f=s.Poly((2-x)**j*(2+x)**(7-j),x)
        z=s.Matrix([f.nth(k)/s.sqrt(s.binomial(7,k)) for k in range(8)])
        equal(A*z,(3-2*s.Rational(j,7)+s.I)*z)
        vecs.append(z)
    assert all((l.T*r)[0]>0 for l,r in it.product(vecs,repeat=2))
    assert len({((21-2*j)*(21-2*k)+49,14*(k-j))
                for j,k in it.product(range(8),repeat=2)})==64
    # Exact compressed occupations on the 127-spin auxiliary.
    b=[1]
    for j in range(1,127):
        b=[a+j*j*c for a,c in zip(b+[0],[0]+b)]
    h=[0]+[127**2*a for a in b]
    vals=[3-2*s.Rational(l,l+r) for l,r in zip(h,b+[0])]
    gap=min(x*x-y*y for x,y in zip(vals,vals[1:]))
    assert gap>0
    beta=gap/16
    assert len({x*x+beta**2*y*y for x,y in it.product(vals,repeat=2)})==128**2
    print("PASS  eight data eigenvectors, overlaps, 64 moment nodes and 16384 readout nodes")


def planar_block():
    """Symbolic compression without using an orthogonal basis of the ground space."""
    r, z, v = s.symbols('r z v', real=True)
    a, b = 2*s.sqrt(2)*r/(1+r**2), (1-r**2)/(1+r**2)
    ops = [kron(X,I),kron(I,X),kron(Y,I),kron(I,Y)]
    h = (2*s.eye(4)-kron(X,X)-kron(Y,Y)+a*(ops[0]-ops[1])
         + b*(kron(Z,I)+kron(I,Z)))
    W = s.Matrix([[0,-r**2],[1,-s.sqrt(2)*r],[1,0],[0,1]])
    assert (h*W).applyfunc(s.cancel) == s.zeros(4,2)
    polynomial = h.charpoly(v)
    assert s.cancel(polynomial.as_expr().subs(polynomial.gen,v)
                    -v**2*((v-4)**2-16*r**2/(1+r**2)**2)) == 0
    G = W.T*W
    D = r**4+r**2+1
    assert s.expand(G.det()-2*D)==0
    reps = []
    for O in ops:
        R = G.inv()*W.T*O*W
        reps.append((R-s.trace(R)*I/2).applyfunc(s.factor))
    u = (r**4+1)**2/(2*D**2)
    w = (1+r**2)**2/(2*D)
    f = r**4*((r**2+r**(-2))**2-2*(r**2+r**(-2))-4)
    cross = f/(2*D**2)
    assert s.expand((z*z-2*z-4).subs(z,1+s.sqrt(5)))==0
    gram = s.Matrix([[u,cross,0,0],[cross,u,0,0],[0,0,w,w],[0,0,w,w]])
    for i,j in it.product(range(4),repeat=2):
        assert s.cancel(s.trace(reps[i]*reps[j])/2-gram[i,j])==0
    assert reps[2]==reps[3]
    # Test all three logical directions, including the orientation invariant.
    triple = s.trace(reps[0]*reps[2]*reps[1])/(2*s.I)
    # This expression is positive for r>1, fixing the orientation.
    assert s.cancel(triple-s.sqrt(2)*r*(r**2-1)*(r**2+1)**2/(2*D**2))==0
    assert s.cancel(triple**2-w*(u**2-cross**2))==0
    print("PASS  XY doublet kernel, spectrum, 16 Gram entries and oriented volume")


def planar_split():
    frames = []
    for P in (I,X):
        for i,j in it.product((1,-1),repeat=2):
            frames.append(P*s.diag(i,j))
    bonds = {tuple(P*s.diag(i,j)) for P in (I,X)
             for i,j in it.product((-2,-1,0,1,2),repeat=2)}
    count = 0
    for L,b in it.product(frames,bonds):
        A = L*s.Matrix(2,2,b)
        assert any((A*R).is_diagonal() and all((A*R)[i,i]<=0 for i in range(2))
                   for R in frames)
        count += 1
    # Direct centered Pauli covariances and the full three-spin second-order
    # Schur matrix with counterterms, in auxiliary-first order.
    for v in ([0,0,1],[1,0,0],[0,-1,0],[s.Rational(3,5),0,s.Rational(4,5)],
              [0,s.Rational(4,5),s.Rational(3,5)]):
        v=s.Matrix(v)
        P=(I+sum((v[i]*axes[i] for i in range(3)),s.zeros(2)))/2
        Q=I-P
        q,d=3,s.Rational(7,2)
        L=sum((-q*kron(axes[i]-v[i]*I,axes[i],I) for i in range(2)),s.zeros(8))
        R=sum((-q*kron(axes[i]-v[i]*I,I,axes[i]) for i in range(2)),s.zeros(8))
        p,r=kron(P,s.eye(4)),kron(Q/d,s.eye(4))
        equal(p*(L+R)*p,s.zeros(8))
        self_terms=p*(L*r*L+R*r*R)*p
        S=self_terms-p*(L+R)*r*(L+R)*p
        target=-2*q*q/d*sum(((1-v[i]**2)*kron(axes[i],axes[i]) for i in range(2)),s.zeros(4))
        equal(S,kron(P,target))
    print("PASS ",count,"planar sign/permutation cases and 5 centered XY mediator matrices")


def wire(m,k,L,spin=False,steep=False):
    """Solve the Dirichlet problem directly. All data are exact rationals."""
    N=2*L*(m+1)+1
    centers=list(range(2*L,N-1,2*L))
    assert len(centers)==m
    rs=[1-s.Rational(min(i,L+1-i,k),k**2) for i in range(1,L+1)]
    if steep:
        rs=[s.Rational(1,16)]*L
    w=[s.S.One]
    for r in rs+rs:
        w.append(w[-1]*r)
    p=w[L]
    g=1+2*sum(t**2 for t in w[1:L])
    tau=1/sum(1/(w[i]*w[i-1]) for i in range(1,L+1))
    assert p*p/L<=tau<=16*p*p and w[-1]==p*p
    edges=[]
    for j,c in enumerate(centers):
        for direction in (-1,1):
            length=2*L if (j==0 and direction==-1 or j==m-1 and direction==1) else L
            for i in range(length):
                edges.append((c+direction*i,c+direction*(i+1),rs[i%L]))
    assert sorted(min(u,v) for u,v,_ in edges)==list(range(N-1))
    h=s.zeros(N)
    for u,v,r in edges:
        h[u,u]+=2*r
        h[v,v]+=2/r
        h[u,v]=h[v,u]=-2
        assert 2*(r+1/r)-4 >= (r+1/r)/(k**4)
    C=s.eye(N)[:,centers]
    Zidx=[i for i in range(N) if i not in centers]
    W=C-s.eye(N)[:,Zidx]*h.extract(Zidx,Zidx).inv()*h.extract(Zidx,centers)
    lap=s.zeros(m)
    for i in range(m-1):
        lap[i:i+2,i:i+2]+=s.Matrix([[1,-1],[-1,1]])
    equal(h*W,C*lap*tau)
    equal(W.T*h*W,lap*tau)
    W0=s.zeros(N,m)
    for c in range(m):
        for i in range(1-L,L):
            W0[centers[c]+i,c]=w[abs(i)]
    equal(W0.T*W0,g*s.eye(m))
    assert max(abs(x) for x in W-W0)<=L*p
    assert W[0,0]==W[-1,-1]==p**2
    for i in range(N-1):
        for j,l in it.combinations(range(m),2):
            expected=tau/2 if l==j+1 and centers[j]<=i<centers[l] else 0
            assert W.extract([i,i+1],[j,l]).det()==expected
    # Check coercivity on the Dirichlet part by exact tridiagonal elimination.
    prev=None
    for i in Zidx:
        pivot=h[i,i]-s.Rational(1,2*L**2)
        if prev==i-1:
            pivot-=4/last
        assert pivot>0
        prev,last=i,pivot
    signs = [-3, -s.Rational(13,12)] if steep else [-1,-s.Rational(1,4),0,s.Rational(5,4),3]
    for sign in map(s.Rational,signs):
        fields=[s.S.Zero]*N
        offset=0
        for u,v,r in edges:
            assert 2*(r+1/r)+4*sign >= (r+1/r)/k**4
            fields[u]-=sign+r
            fields[v]-=sign+1/r
            offset+=sign+r+1/r
        end=2*(1+sign) if sign>=-1 else s.S.Zero
        for i in [0,N-1]:
            fields[i]-=end/2
            offset+=end/2
        assert all(abs(f)<=2*(16+abs(sign)) for f in fields)
        if not steep:
            assert all(abs(f+2*(sign+1))<=s.Rational(3,k*k) for f in fields)
        if not spin:
            continue
        # Every bit string, in the physical spin basis. Compare diagonal
        # energies and all hopping signs before/after the alternating gauge.
        den=s.ilcm(*(s.denom(x) for x in fields+[offset,end]+list(h.diagonal())))
        def lift(x):
            assert (x*den).is_Integer
            return int(x*den)
        hz=list(map(lift,fields))
        diag=list(map(lift,h.diagonal()))
        const,boundary=lift(offset),lift(end)
        sj=lift(sign)
        for bits in it.product((0,1),repeat=N):
            b=[1-2*x for x in bits]
            e=const+sum(f*x for f,x in zip(hz,b))
            e+=sj*sum(x*y for x,y in zip(b,b[1:]))
            f=sum(diag[i]*bits[i] for i in range(N))
            f+=4*sj*sum(x*y for x,y in zip(bits,bits[1:]))+boundary*(bits[0]+bits[-1])
            assert e==f, (sign,bits,e,f,e-f)
            for i in range(N-1):
                if bits[i]!=bits[i+1]:
                    gauge=(-1)**((i%2)+(i+1)%2)
                    assert -2*gauge==2
    if spin:
        spin_sectors(h,W,W0,centers,g,tau*lap)
    print("PASS  wire", (m,k,L), "N =",N, "anisotropies", signs, "endpoints, pivots, minors")


def spin_sectors(h,W,W0,centers,g,Hlog):
    """Use unnormalized wedge columns to avoid all numerical eigensolvers.
    Check the spin action against derivatives of Gram minors in every sector.
    """
    N,m=W.shape
    def wedge(A,J):
        if not J:
            return {():s.S.One}
        return {S:e for S in it.combinations(range(N),len(J))
                if (e:=A.extract(S,J).det())}
    def prod(a,b):
        return sum(c*b.get(key,0) for key,c in a.items())
    def apply_F(a):
        out={}
        for state,v in a.items():
            out[state]=out.get(state,0)+sum(h[i,i] for i in state)*v
            for i in state:
                for j in (i-1,i+1):
                    if 0<=j<N and j not in state:
                        key=tuple(sorted(set(state)^{i,j}))
                        out[key]=out.get(key,0)-2*v
        return out
    gram=W.T*W
    t=s.Symbol('t',real=True)
    groups=list(it.chain.from_iterable(it.combinations(range(m),a) for a in range(m+1)))
    F={a:wedge(W,a) for a in groups}
    F0={a:wedge(W0,a) for a in groups}
    for a in groups:
        v=apply_F(F[a])
        for b in groups:
            if len(b)==len(a):
                poly=(gram+t*Hlog).extract(b,a).det()
                assert prod(F[b],F[a])==poly.subs(t,0)
                assert prod(F[b],v)==poly.expand().coeff(t,1)
            for j,c in enumerate(centers):
                # Physical lowering at one center, without Jordan-Wigner signs.
                y={tuple(i for i in S if i!=c):v for S,v in F0[a].items() if c in S}
                expected=g**len(b) if j in a and set(b)==set(a)-{j} else 0
                assert prod(F0[b],y)==expected
                occ={S:v for S,v in F0[a].items() if c in S}
                assert prod(F0[b],occ)==(g**(len(a)-1) if a==b and j in a else 0)
    print("PASS  all spin-sector compressions and center flips on",N,"physical sites")


def scales():
    from fractions import Fraction
    for m,B,k,eps_den in [(2,8,4,1),(7,75,2,17),(128,2**64,16,2**128)]:
        A=(2**20*(m+1)*B*k*eps_den-1).bit_length()
        T=256*A
        N=2*k*(T+2)*(m+1)+1
        assert (2**20*(N*B)**20*eps_den)<=2**T
        for eta in [Fraction(1,8),Fraction(1,2),Fraction(1),Fraction(2)]:
            d=int(-(-8//eta))
            t=(max(2**20*(m+1)*B*eps_den,2**12*(d+2))-1).bit_length()
            q=2**(d*t)
            a=(2**20*(m+1)*B*q*eps_den-1).bit_length()
            n=2*q*(256*a+2)*(m+1)+1
            assert n<=q*2**(3*t)
            assert 5**eta.denominator*n**(2*eta.denominator-eta.numerator)<=q**(2*eta.denominator)
    print("PASS  finite precision and field-radius scale examples")



def full_length(steep=False):
    """Evaluate an actual Lemma 2 scale choice, with no large spin matrices."""
    try:
        from gmpy2 import mpq as F  # optional acceleration for large exact scalars
    except ImportError:
        from fractions import Fraction as F
    from math import isqrt
    m,B,k=3,16,2
    assert k in (2,4)
    delta,l=F(1,4),2
    eps=delta/(16*l)
    A=(2**20*(m+1)*B*k*eps.denominator-1).bit_length()
    T=256*A
    L=k*(T+2)
    N=2*L*(m+1)+1
    # Sum the two geometric series on each run of equal ratios exactly.
    taper=[1-F(i,k*k) for i in range(1,k)]
    runs=[(x,1) for x in taper]+[(1-F(1,k),L-2*k+2)]+[(x,1) for x in reversed(taper)]
    if steep:
        runs=[(F(1,B),L)]
    assert sum(v for r,v in runs)==L
    def segment(runs):
        p,R,sq=F(1),F(0),F(0)
        for r,a in runs:
            t=r**(2*a)
            R+=r*(1/t-1)/(2*p*p*(1-r*r))
            sq+=p*p*r*r*(1-t)/(1-r*r)
            p*=r**a
        return p,R,1+2*(sq-p*p)
    # Direct summation on a shorter profile validates both grouped sums.
    short=[(v,1 if c==1 else 9) for v,c in runs]
    weights=[F(1)]
    for v,c in short:
        for _ in range(c):
            weights.append(weights[-1]*v)
    assert segment(short)==(weights[-1],sum(1/(2*x*y) for x,y in zip(weights,weights[1:])),
                           1+2*sum(x*x for x in weights[1:-1]))
    p,R,g=segment(runs)
    tau=1/(2*R)
    mu=tau/(2*g)
    gamma=F(1,4*k**4*L**2)
    assert B**(2*(T+2))*p>=1 and p<=F(1,2**T)
    assert p*p/L<=tau<=16*p*p and p*p/(4*L*L)<=mu<=B*p*p
    assert 42*N*B*tau<=gamma/2
    assert 100*N**6*B**2*tau*p+2*(32*N*B*tau)**2/gamma < eps*mu/2
    den=2**(32*B*m*eps.denominator).bit_length()
    root=F(isqrt(g.numerator*den**2//g.denominator),den)
    assert root**2<=g<(root+F(1,den))**2
    assert F(2*B*m,den)<eps/4
    fields=[(1,2,3),(-3,1,-1),(2,-1,-3)]
    for sgn in ([-3,F(-9,7)] if steep else [-1,F(-1,3),0,F(3,2),3]):
        bg=0 if steep else -2*(1+sgn)
        radius=4*B+2 if steep else F(5,k*k)
        for x in [v for v,_ in runs]:
            for y in [v for v,_ in runs]:
                if abs(x-y)<=F(1,k*k):
                    assert abs((-2*sgn-1/x-y)-bg)<=(radius if steep else F(3,k*k))
        r=runs[0][0]
        assert abs(-2*(sgn+1/r)-bg)<=(radius if steep else F(3,k*k))
        end=2*(1+F(sgn)) if sgn>=-1 else F(0)
        assert abs(-sgn-1/r-end/2-bg)<=(radius if steep else F(3,k*k))
        # Full identity offset on all 2(m+1) arms, including the two end terms.
        offset=2*(m+1)*sum(n*(sgn+x+1/x) for x,n in runs)+end
        for (x,y,z),degree in zip(fields,(1,2,1)):
            zz=-2*(sgn+r)+mu*g*(z+degree)
            assert (mu*root)**2*(x*x+y*y)+(zz-bg)**2<=radius**2
            offset+=mu*(z-g*(z+degree))
        c0=F(-1,3)
        scale=l/mu
        alpha,beta=F(-1),F(-1)+delta
        cstar=c0+scale*offset
        a=(alpha+7*delta/16-cstar)/scale
        b=(beta-7*delta/16-cstar)/scale
        assert b-a==delta/(8*scale)
        assert a==mu*((alpha+3*delta/8-c0)/l+eps)-offset
        assert b==mu*((beta-3*delta/8-c0)/l-eps)-offset
    print("PASS  exact grouped sums, " + ("steep" if steep else "tapered") + " fields and thresholds at N =",N)




def current_and_collision(m):
    """Use exact rational invariant subspaces of real tridiagonal matrices.

    This checks the oriented cut identity and the full Fock hopping map.
    The reflection-even subspace used here need not be a bottom space.
    """
    n=2*m
    Q=s.Rational
    h=s.diag(*[2+Q(min(i,n-1-i),11) for i in range(n)])
    for i in range(n-1):
        h[i,i+1]=h[i+1,i]=-1
    # Orbitals deliberately unnormalized, with common squared norm 2.
    A=s.eye(n)[:,:m]+s.eye(n)[::-1,:m]
    rot=s.eye(m)
    for j in range(m-1):
        R=s.eye(m)
        R[j:j+2,j:j+2]=s.Matrix([[3,4],[-4,3]])/5
        rot=rot*R
    A=A*rot
    K=A.T*h*A/2
    equal(A.T*A,2*s.eye(m))
    equal(h*A,A*K)
    flux=s.zeros(m)
    for i in range(n):
        v=A[i,:]
        nxt=A[i+1,:] if i+1<n else s.zeros(1,m)
        flux-=v.T*(v*K)-(v*K).T*v
        equal(flux,v.T*nxt-nxt.T*v)
    spin=list(it.product(range(2),repeat=m))
    def det(X):
        if len(set(X))!=len(X) or min(X)<0 or max(X)>=n:
            return 0
        return A[sorted(X),:].det()
    coeff={X:det(X) for X in it.combinations(range(n),m)}
    assert sum(t*t for t in coeff.values())==2**m
    def insert(d,k,v):
        d[k]=d.get(k,0)+v
        if not d[k]:
            del d[k]
    for z in spin:
        observed={}
        expected={}
        for X,wt in coeff.items():
            if not wt:
                continue
            modes=tuple(2*x+a for x,a in zip(X,z))
            insert(observed,modes,wt*(sum(h[x,x] for x in X)-s.trace(K)))
            for i,start in enumerate(modes):
                rem=modes[:i]+modes[i+1:]
                for dest in (start-2,start+2):
                    if 0<=dest<2*n and dest not in rem:
                        idx=sum(t<dest for t in rem)
                        insert(observed,rem[:idx]+(dest,)+rem[idx:],
                               -wt*(-1)**(i+idx))
        for x in range(n):
            for Y in it.combinations([i for i in range(n) if i!=x],m-2):
                j=sum(t<x for t in Y)
                if z[j]==z[j+1]:
                    continue
                pair=det(Y+(x-1,x))+det(Y+(x,x+1))
                residual=z[:j]+z[j+2:]
                out=tuple(sorted([2*t+a for t,a in zip(Y,residual)]+[2*x,2*x+1]))
                insert(expected,out,(z[j]-z[j+1])*pair)
        assert observed==expected
    print("PASS  exact cut flux and full outgoing collision amplitudes,", m, "electrons")


def singlet_maps(m):
    """Check the ideal double maps and the exact half-filled hopping square."""
    from fractions import Fraction as F
    spin=list(it.product(range(2),repeat=m))
    # Disjoint two-site orbitals with a gap site between them.
    n=3*m
    orbitals=[{3*i:F(3,5),3*i+1:F(4,5)} for i in range(m)]
    b=[]
    for e in range(m-1):
        old=F(0)
        row=[]
        for x in range(n):
            t=old+orbitals[e].get(x,F(0))**2-orbitals[e+1].get(x,F(0))**2
            row.append(t+old)
            old=t
        assert old==0 and min(row)>=0
        b.append(row)
    S=sum(x*x for x in b[0])
    assert all(sum(x*x for x in row)==S for row in b)
    cols=[]
    half=[]
    for z in spin:
        col={}
        hc={}
        modes=tuple(2*i+a for i,a in enumerate(z))
        for i,start in enumerate(modes):
            rem=modes[:i]+modes[i+1:]
            for end in (start-2,start+2):
                if 0<=end<2*m and end not in rem:
                    idx=sum(t<end for t in rem)
                    key=rem[:idx]+(end,)+rem[idx:]
                    hc[key]=hc.get(key,0)-(-1)**(idx+i)
        for e,row in enumerate(b):
            if z[e]==z[e+1]:
                continue
            rest=[j for j in range(m) if j not in (e,e+1)]
            interval=[x for x,v in enumerate(row) if v]
            for x in interval:
                for spectator in it.product(*(orbitals[j] for j in rest)):
                    assert x not in spectator
                    out=tuple(sorted([2*t+z[j] for j,t in zip(rest,spectator)]+[2*x,2*x+1]))
                    amp=(z[e]-z[e+1])*row[x]
                    for j,t in zip(rest,spectator):
                        amp*=orbitals[j][t]
                    col[out]=col.get(out,0)+amp
        cols.append(col)
        half.append(hc)
    def gram(c):
        return s.Matrix([[sum(v*other.get(k,0) for k,v in x.items())
                          for x in c] for other in c])
    target=sum((kron(s.eye(2**i),s.eye(4)-sum((kron(o,o) for o in axes),s.zeros(4)),
                     s.eye(2**(m-2-i))) for i in range(m-1)),s.zeros(2**m))
    equal(gram(cols),s.Rational(S)*target/2)
    equal(gram(half),target)
    print("PASS  full ideal contact Gram and actual half-filled hopping square,",m,"spins")


def hubbard_profile(m,k,L):
    """Use exact rationals for a finite Dirichlet well, its contact shape
    and the relative-coordinate trial state. Includes both boundary edges.
    """
    from fractions import Fraction as F
    from math import isqrt
    assert isqrt(k)**2==k and L>=2*k
    R=isqrt(k)
    n=2*L*(m+1)-1
    centers=[2*L*j for j in range(1,m+1)]
    ratios=[]
    for i in range(1,L+1):
        t=F(min(i,L+1-i,k),k)
        ratios.append(1-(3*t*t-2*t**3)/k)
    w=[F(1)]
    resistance=[F(0)]
    for r in ratios*2:
        w.append(r*w[-1])
        resistance.append(resistance[-1]+1/(w[-2]*w[-1]))
    p=w[L]
    g=1+2*sum(x*x for x in w[1:L])
    tau=1/(2*resistance[L])
    outer=1/resistance[2*L]
    assert F(k,16)<=g<=2*L
    assert p*p/(2*L)<=tau<=8*p*p/k
    assert outer==2*tau*p*p/(1+p*p)
    diag=[F(0)]*(n+2)
    A=[[F(0)]*m for _ in range(n+2)]
    for j,c in enumerate(centers):
        A[c][j]=F(1)
        for sign in (-1,1):
            terminal=j+sign not in range(m)
            for i in range(1,(2 if terminal else 1)*L+1):
                x=c+sign*i
                r=ratios[(i-1)%L]
                diag[x-sign]+=r
                diag[x]+=1/r
                f=resistance[i]*(outer if terminal else tau)
                A[x][j]=w[i]*(1-f)
                if not terminal:
                    A[x][j+sign]=w[i]*f
    v=[x-2 for x in diag[1:-1]]
    assert max(map(abs,v))<=F(8,k*k)
    assert max(abs(a-b) for a,b in zip(v,v[1:]))<=F(100,k**3)
    assert not any(A[0]+A[-1])
    for x in range(1,n+1):
        for j in range(m):
            y=diag[x]*A[x][j]-A[x-1][j]-A[x+1][j]
            d=int(j>0)+int(j<m-1)
            want=(tau*d+(outer if d==1 else 0)) if x==centers[j] else (
                -tau if abs(x-centers[j])==2*L and x in centers else 0)
            assert y==want
    # Exact inertia at two trial scales. Count negative pivots
    # using the tridiagonal Sturm sequence. These tests use short wells
    # and check both counts directly, without the large parameter bound.
    def below(t):
        prev,cur=F(1),diag[1]-t
        signs=[1]
        for j in range(2,n+1):
            if cur:
                signs.append(1 if cur>0 else -1)
            prev,cur=cur,(diag[j]-t)*cur-prev
        assert cur!=0
        signs.append(1 if cur>0 else -1)
        return sum(a!=b for a,b in zip(signs,signs[1:]))
    assert below(F(0))==0
    assert below(12*tau/g)>=m
    assert below(F(1,4*L**2))<=m
    def density(j,x):
        t=abs(centers[j]-x)
        return w[t]**2/g if t<L else F(0)
    norms=[]
    for e in range(m-1):
        a=F(0)
        shape=[F(0)]
        for x in range(1,n+1):
            b=a+density(e,x)-density(e+1,x)
            shape.append(a+b)
            a=b
        shape.append(F(0))
        S=sum(x*x for x in shape)
        norms.append(S)
        assert a==0 and min(shape)>=0 and max(shape)<=2
        assert F(k,4)<=S<=16*L
        assert max(abs(x-y) for x,y in zip(shape,shape[1:]))<=F(32,k)
        first=centers[e]-L+1
        last=centers[e+1]+L-1
        assert not any(shape[:first]+shape[last+1:])
        def pair(x,y):
            return min(shape[x],shape[y])*F(max(0,R-abs(x-y)),R)
        assert all(pair(x,x)==shape[x] for x in range(n+2))
        norm=diff=F(0)
        for x in range(first-1,last+1):
            for y in range(max(first,x-R),min(last,x+R)+1):
                norm+=pair(x,y)**2
                diff+=2*(pair(x+1,y)-pair(x,y))**2
        assert norm<=3*R*S
        assert diff<=2*(4*L+2)*(2*R+3)*(F(32,k)+F(2,R))**2
    assert len(set(norms))==1
    print("PASS  exact smooth wells, inertia, endpoint conductance, contact shape and extension, N =",n)



def magnetic_transform():
    # General row identity including exterior edges, followed by its
    # alternating special case and a complete two-particle check.
    a,left,right,d=s.symbols("a left right d",real=True)
    omega=-(2+d)*a+left+right
    for sign in (-1,1):
        t=1+sign*a
        assert s.expand(t**2*(2+d+sign*omega)
                        -t*(2+sign*(left+right))-t*(d+a*omega))==0
    a,l,r,d=s.symbols("a l r d",real=True)
    for sign in (-1,1):
        t=1+sign*a
        left=1-sign*l
        right=1-sign*r
        omega=-sign*((2+d)*a+l+r)
        v=d-4*a**2
        excess=t*(v-d*a*a-a*(l-2*a+r))
        assert s.expand(t*t*(2+d+omega)-t*left-t*right-excess)==0
    # Exact first-quantized comparison, including contact and spin mixing.
    Q=s.Rational
    n=4
    amp=[Q(x,256) for x in (9,7,8,10)]
    a=[amp[0]]+amp+[amp[-1]]
    d=Q(1,64)
    one=s.eye(2*n)
    def diag(blocks):
        return s.diag(*blocks)
    def t(x):
        return I+(-1)**x*a[x]*Z
    T=diag([t(i) for i in range(1,n+1)])
    h=s.diag(*[2+d-4*a[i]**2 for i in range(1,n+1)])
    for i in range(n-1):
        h[i,i+1]=h[i+1,i]=-1
    h=kron(h,I)
    hb=h+diag([4*a[i]**2*I-(-1)**i*((2+d)*a[i]+a[i-1]+a[i+1])*Z
               for i in range(1,n+1)])
    predicted=s.zeros(2*n)
    for i in range(n+1):
        diff=s.zeros(1,n)
        if i>0:
            diff[i-1]-=1
        if i<n:
            diff[i]+=1
        predicted+=kron(diff.T*diff,t(i)*t(i+1))
    predicted+=diag([t(i)*(d-4*a[i]**2-d*a[i]**2-a[i]*(a[i-1]-2*a[i]+a[i+1]))
                     for i in range(1,n+1)])
    equal(predicted,T*hb*T)
    contact=s.diag(*[int(i//2==j//2) for i in range(2*n) for j in range(2*n)])
    W=diag([Q(i+1,512)*(X-Y+Z) for i in range(n)])
    V=kron(W,one)+kron(one,W)
    U=Q(11,5)
    shift=Q(3,7)
    penalty=U*contact-shift*s.eye((2*n)**2)
    R=predicted-h
    M=T*T
    TT=kron(T,T)
    F=kron(h,one)+kron(one,h)
    actual=TT*(kron(hb,one)+kron(one,hb)+penalty+V)*TT
    correction=kron(R,M)+kron(M,R)+kron(h,M-one)+kron(M-one,h)
    correction+=penalty*(TT**2-s.eye(TT.rows))+TT*V*TT-V
    equal(actual,F+penalty+V+correction)
    print("PASS  symbolic alternating cancellation, both ends and full two-electron congruence")


def constant_ratio():
    from fractions import Fraction as F
    for a,critical in [(F(5,4),F(1,2)),(F(13,12),F(2,3)),(F(41,40),F(4,5))]:
        assert critical+1/critical==2*a
        r=critical-F(1,1024)
        k=32
        assert r**k<=F(1,2)
        assert 1-2*a/(r+1/r)>=F(1,2*k**4)
        cap=2*(a-critical)+F(1,64)
        fields=[2*(a-r),2*(a-1/r),2*a-r-1/r,a-1/r]
        assert max(map(abs,fields))+F(2,k*k)<=cap
    print("PASS  attractive constant-ratio profiles and strict field margins")


def periodic_slope():
    # Exercise incomplete periods and both endpoint edges.
    from fractions import Fraction as F
    for period in (4,8,12,32):
        slopes=[F(4*min(x,period-x),period)-1 for x in range(period)]
        r=[F(0)]
        for t in slopes:
            r.append(r[-1]+t)
        assert r[-1]==0 and max(map(abs,r))<=period
        assert all(abs(t-slopes[j-1])==F(4,period) for j,t in enumerate(slopes))
        kappa=sum(t*t for t in slopes)/period
        assert kappa==F(1,3)+F(8,3*period**2)
        k=128*period**2
        n=2*period+3
        d=F(32,k*k)
        env=[F(9,k)+F(j,k*k) for j in range(n)]
        env=[env[0]]+env+[env[-1]]
        a=[r[i%period]*x for i,x in enumerate(env)]
        omega=[-(2+d)*a[x]+a[x-1]+a[x+1] for x in range(1,n+1)]
        assert max(map(abs,omega))<=F(200,k*period)
        u=[F(0)]+[F((j*j+3)%17,19) for j in range(n)]+[F(0)]
        da=[y-x for x,y in zip(a,a[1:])]
        lhs=-sum(a[x]*omega[x-1]*u[x] for x in range(1,n+1))
        rhs=d*sum(x*x*y for x,y in zip(a,u))
        rhs+=sum(v*v*u[x]+a[x+1]*v*(u[x+1]-u[x]) for x,v in enumerate(da))
        assert lhs==rhs
        osc=sum((slopes[x%period]**2-kappa)*env[x]**2*u[x] for x in range(n+1))
        assert abs(osc)<=period*sum(abs(env[x+1]**2*u[x+1]-env[x]**2*u[x])
                                     for x in range(n+1))
    print("PASS  periodic slopes, incomplete periods and summation by parts")


def calibration():
    """Use the two lowest orbitals of a four-site Dirichlet chain.
    Compare prefix determinants with enumeration and the predicted
    correction with the full two-particle compression.
    """
    n=4
    f=(1+s.sqrt(5))/2
    U=s.Matrix([[1,f],[f,1],[f,-1],[1,-f]])
    norm=2*(1+f*f)
    h=s.diag(*[2]*n)
    for i in range(n-1):
        h[i,i+1]=h[i+1,i]=-1
    eig=s.diag(2-f,3-f)
    equal(h*U,U*eig)
    equal(U.T*U,norm*s.eye(2))
    Pi=(U*U.T/norm).applyfunc(s.radsimp)
    E0=s.trace(eig)
    z=s.Symbol('z')
    amp={x:s.radsimp(U[list(x),:].det()/norm) for x in it.combinations(range(n),2)}
    pos=s.zeros(2,n)
    prev=[0,0]
    for x in range(n):
        prefix=s.diag(*[int(i<=x) for i in range(n)])
        gen=s.Poly((s.eye(n)+(z-1)*prefix*Pi).det(method='berkowitz').expand(),z)
        direct=sum(v**2*z**sum(i<=x for i in K) for K,v in amp.items())
        assert s.expand(gen.as_expr()-direct)==0
        for j in range(2):
            c=sum(gen.nth(k) for k in range(j+1,n+1))
            pos[j,x]=s.expand(c-prev[j])
            prev[j]=c
    equal(pos*s.ones(n,1),s.ones(2,1))
    wells=s.Matrix([[1,0],[1,0],[0,1],[0,1]])
    P=pos*wells
    assert P[0,1]>0 and P[1,0]>0
    assert min(P[0,0],P[1,1])>s.Rational(3,4)
    H=s.diag(0,s.Rational(1,2),2,5)
    for b in (1,3,13):
        approx=(s.eye(4)+H**b).inv()
        assert max(map(abs,approx-s.diag(1,1,0,0)))<=s.Rational(1,2**b)
    d=s.Rational(1,32)
    a=[s.Rational(i,64) for i in (0,-1,-1,0,0,-1)]
    om=[-(2+d)*a[i]+a[i-1]+a[i+1] for i in range(1,n+1)]
    D=s.diag(*a[1:-1])
    O=s.diag(*om)
    h1=kron(h,I)
    A=kron(D,Z)
    one=s.eye(2*n)
    T=one+A
    hb=h1+d*one+kron(O,Z)
    R=T*hb*T-h1
    scalar=d*s.eye(n)+2*D*O+D*(h+d*s.eye(n))*D
    q=(s.eye(n)+D**2)*O+2*d*D
    equal(R-h1*A-A*h1,kron(scalar,I)+kron(q,Z))
    beta0=s.expand(s.trace(Pi*scalar))
    beta=(pos*q*s.ones(n,1)).applyfunc(s.expand)
    gamma=(-P.inv()*beta).applyfunc(s.radsimp)
    assert beta!=s.zeros(2,1)
    J=s.zeros((2*n)**2,4)
    for (x,y),v in amp.items():
        for i,j in it.product(range(2),repeat=2):
            l,r=2*x+i,2*y+j
            J[l*2*n+r,2*i+j]=v/s.sqrt(2)
            J[r*2*n+l,2*i+j]=-v/s.sqrt(2)
    equal(J.T*J,s.eye(4))
    def lift(H):
        return kron(H,one)+kron(one,H)
    # Keep R exactly and independently form the first metric terms.
    lin=lift(R)+2*(kron(h1,A)+kron(A,h1))-2*E0*lift(A)
    expected=beta0*s.eye(4)+beta[0]*kron(Z,I)+beta[1]*kron(I,Z)
    equal(J.T*lin*J,expected)
    correction=lift(kron(s.diag(*(wells*gamma)),Z))
    equal(J.T*(lin+correction)*J,beta0*s.eye(4))
    print("PASS  occupied filter, prefix probabilities, linear error and well calibration")


def field_free_tail():
    """Solve the outer arm with an arbitrary length of unprogrammed sites.
    Keep the interface hopping in the tridiagonal elimination.
    """
    from fractions import Fraction as F
    k,L=4,10
    rs=[]
    for i in range(1,L+1):
        x=F(min(i,L+1-i,k),k)
        rs.append(1-(3*x*x-2*x**3)/k)
    w,R=[F(1)],[F(0)]
    for r in rs*2:
        w.append(w[-1]*r)
        R.append(R[-1]+1/(w[-1]*w[-2]))
    d=F(32,k*k)
    assert 1/rs[-1]-1<=d/2
    arm=[1/r+t for r,t in zip(rs*2,(rs*2)[1:])]
    for extra in (0,1,2,11,53):
        diag=arm+[2+d]*extra
        for j in range(len(diag)-2,-1,-1):
            diag[j]-=1/diag[j+1]
        vals=[F(1)]
        for pivot in diag:
            assert pivot>0
            vals.append(vals[-1]/pivot)
        vals.append(F(0))
        tau=rs[0]-vals[1]
        assert 0<tau<=1/R[-1]
        assert (tau==1/R[-1])==(not extra)
        for j in range(2*L+1):
            assert vals[j]==w[j]*(1-tau*R[j])
        assert d*sum(x*x for x in vals[2*L:])<=2*tau
        q=1-F(1,k)
        for E in [F(0),d/4,d/2]:
            z=[F(0),F(1)]
            for _ in range(extra):
                z.append((2+d-E)*z[-1]-z[-2])
            assert all(abs(x)<=q*abs(y) for x,y in zip(z,z[1:]))
    for ell in (4,8,16):
        n=3*ell-1
        r=[0]
        for x in range(n+1):
            j=(x-n+ell//4)%ell
            r.append(r[-1]+F(4*min(j,ell-j),ell)-1)
        assert r[n]==r[n+1]==0
        a=[v*F(x+1,256) for x,v in enumerate(r)]+[0]*7
        assert all((2+d)*a[i]-a[i-1]-a[i+1]==0 for i in range(n+1,len(a)-1))
    for nu,xi,omega,delta in [(0,F(1,20),F(1,100),1),(1,F(201,100),F(3,4),F(1,4)),
                               (F(149,100),3,1,F(1,50))]:
        t=(2*F(nu)/3+min(1,omega,F(xi)/3))/2
        eta=min(F(3,2)-nu/t,xi/t-3,omega/t-1,delta)
        assert 0<eta<=F(3,2)
        power=2*(-(-4500//eta))
        assert power*(F(3,2)-nu/t)>=9000>2204
        assert power*(xi/t-3)>=9000>4141
        assert power*(omega/t-1)>=9000>2
        assert power*delta>=9000>1
    print("PASS  field-free interval, response, decay, interface and parameter choices")


def exponent_checks():
    """Compare integer exponents for W >= 2^40, sqrt(k) >= W^3000."""
    def check(terms,target,extra_factor=1):
        leading=max(p for c,p in terms)
        assert all(c>0 for c,p in terms)
        assert leading < target
        assert extra_factor*sum(c for c,p in terms) < 2**40
    p=-512
    invR=-3000
    chi=-2200
    alpha=chi+invR
    # mu <= W^8 / k^3, mu >= W^-4140 / k^3.
    check([(2,4+2*p)],-40,2)
    check([(1,-50)],-40,4)
    check([(1,10+2*invR),(1,10+alpha)],-50,4)
    direct=[(1,30+p),(1,20+4140+2*chi)]
    lower=direct+[(16,-7),(1,75+4140+2*chi)]
    check(lower,-3)
    y=10+2*invR
    upper=direct+[(1,49+2*p),(1,16+invR),(2,2+y),(1,2+2*y)]
    upper+=[(1,28+alpha),(4,19+2070+chi),(1,3+2*y)]
    check(upper,-3)
    check([(2,5+alpha),(2,2+alpha)],-3)
    check([(200,-3)],-1)
    # Multiply the calibration and programmed fields by k*ell.
    check([(2,6+2*chi+2*invR),(1,9+chi+3*invR),(1,-4200+chi+3*invR)],0)
    check([(202,2200+3)],9000)
    assert 8*80**3*8<2**(36-3)
    print("PASS  scalar lower, upper, normalization, rounding and field budgets")


if __name__ == '__main__':
    planar_block()
    planar_split()
    wire(2,2,2,True)
    wire(2,2,2,True,True)
    wire(3,2,2,True)
    wire(4,3,7)
    wire(3,2,6,False,True)
    scales()
    full_length()
    full_length(True)
    dimer()
    fourth_order()
    basis()
    for m in (2,3,4):
        current_and_collision(m)
        singlet_maps(m)
    hubbard_profile(3,4,10)
    hubbard_profile(2,9,23)
    magnetic_transform()
    constant_ratio()
    periodic_slope()
    calibration()
    field_free_tail()
    exponent_checks()
    print("All finite checks passed.")

