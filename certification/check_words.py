"""Independent exact arithmetic receipt from actual Vulkan dispatch words.

Tarskian checks widened u64 add/mul/sub before reduction modulo 2**32.
This is a finite cross-check, not a compiler correctness theorem.
"""
import csv, collections, hashlib, json, sys
from pathlib import Path
import tarskian as t
M=2**32
def require(condition,detail):
    if not condition: raise ValueError(detail)
def run_checked(ctx,code,a,b):
    n=len(a)
    p=t.program_new(ctx)
    require(p!=0,'program allocation')
    handles=[]
    try:
        for _ in range(3):
            h=t.alloc(ctx,n); require(h!=0,'buffer allocation');handles.append(h)
        ah,bh,oh=handles
        # stack opcodes: A, B, literal, add, mul, sub.
        instrs=[(1,0),(2,0),(4 if code=='ADD' else 5,0)]
        if code=='SUB': instrs=[(1,0),(3,M),(4,0),(2,0),(6,0)]
        for op,arg in instrs: require(t.program_push(ctx,p,op,arg)==0,'program push')
        require(t.program_seal(ctx,p)==0,'program seal')
        for i,(x,y) in enumerate(zip(a,b)):
            require(t.set(ctx,ah,i,x)==0,'input A')
            require(t.set(ctx,bh,i,y)==0,'input B')
        j=t.submit(ctx,p,ah,bh,oh);require(j!=0,'submit')
        require(t.wait(ctx,j)==0,'wait')
        out=[]
        for i in range(n):
            x=t.get(ctx,oh,i);require(t.last_error()==0,'get');out.append(x)
        return out
    finally:
        for h in reversed(handles):require(t.free(ctx,h)==0,'free')
        require(t.program_drop(ctx,p)==0,'drop program')
def check(directory):
    ops=collections.defaultdict(list); rows=collections.defaultdict(list)
    for r in csv.DictReader((directory/'ops.csv').open()):
        k,i,x,y=(int(r[n]) for n in ('kernel','index','x','y'))
        require(i==len(ops[k]),'SSA ordering')
        ops[k].append((r['op'],x,y))
    seen=set()
    for r in csv.DictReader((directory/'words.csv').open()):
        k,n,lane,a,b,got=(int(r[x]) for x in ('kernel','n','lane','a','b','got'))
        key=(k,n,lane);require(key not in seen,'duplicate lane');seen.add(key)
        require(k in ops and n>0 and 0<=lane<n and all(0<=x<M for x in (a,b,got)),'invalid word')
        rows[k].append((n,lane,a,b,got))
    require(set(ops)==set(rows),'missing kernels')
    require(set(ops)==set(range(24)),'unexpected corpus')
    ctx=t.context_new();require(ctx!=0,'context')
    checks=0
    try:
        for k,program in ops.items():
            group=rows[k]
            expected_sizes=[1,63,64,65,127,128,129,1025] if k<7 else ([65,257] if k<23 else [65])
            require({(n,i) for n,i,*_ in group}=={(n,i) for n in expected_sizes for i in range(n)},'incomplete lanes')
            n=len(group);a=[r[2] for r in group];b=[r[3] for r in group];got=[r[4] for r in group]
            values=[]
            for code,x,y in program:
                if code=='A':v=a
                elif code=='B':v=b
                elif code=='L':require(0<=x<M,'literal');v=[x]*n
                else:
                    require(code in ('ADD','SUB','MUL') and 0<=x<len(values) and 0<=y<len(values),'operand')
                    l,r=values[x],values[y]
                    exact=run_checked(ctx,code,l,r)
                    ref=[(p+q if code=='ADD' else (p*q if code=='MUL' else M+p-q)) for p,q in zip(l,r)]
                    require(exact==ref,'Tarskian widened disagreement')
                    v=[p%M for p in ref];checks+=n
                values.append(v)
            require(values[-1]==got,f'Vulkan output mismatch kernel {k}')
    finally:
        require(t.context_drop(ctx)==0,'drop context')
    return {'kernels':len(ops),'actual_words':len(seen),'tarskian_widened_operations':checks,'scope':'finite modulo 2^32 pointwise arithmetic; no universal compiler or driver proof','files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob('*.spv'))},'inputs':{f:hashlib.sha256((directory/f).read_bytes()).hexdigest() for f in ('ops.csv','words.csv')}}
if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
