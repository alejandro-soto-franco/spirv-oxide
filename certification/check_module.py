"""Fail-closed structural translation validator for the bootstrap SPIR-V ABI.

This checks the entire instruction stream against the independently supplied SSA
program and fixed descriptor/index contract, not general SPIR-V semantics.
Run Khronos spirv-val separately for spec validation.
"""
import csv
import struct
import sys
from pathlib import Path
import collections
import json

def require(ok, detail):
    if not ok:
        raise ValueError(detail)

def check_module(raw, program):
    require(len(raw)%4==0 and len(raw)>=20, "word alignment")
    words=struct.unpack(f"<{len(raw)//4}I",raw)
    require(words[:3]==(0x07230203,0x00010300,0) and words[4]==0, "header")
    bound=words[3]
    instr=[]
    pos=5
    while pos<len(words):
        count,opcode=words[pos]>>16,words[pos]&65535
        require(count>0 and pos+count<=len(words), "truncated instruction")
        instr.append((opcode,words[pos+1:pos+count]))
        pos+=count
    cursor=0
    defined=set()
    def define(i):
        require(0<i<bound and i not in defined, f"duplicate/out-of-bound ID {i}")
        defined.add(i)
    def take(op,n):
        nonlocal cursor
        require(cursor<len(instr), "missing instruction")
        actual,args=instr[cursor];cursor+=1
        require(actual==op and len(args)==n, f"instruction {cursor}: expected opcode {op}/{n}, found {actual}/{len(args)}")
        return args
    def fixed(op,*args):
        require(take(op,len(args))==args, f"instruction {cursor}: argument mismatch")
    # Canonical ABI: shader, logical GLSL450, one compute entry and fixed
    # local size, one global invocation counter, three storage-buffer blocks.
    fixed(17,1)
    fixed(14,0,1)
    fixed(15,5,16,0x6e69616d,0,12)
    fixed(16,16,17,64,1,1)
    fixed(71,12,11,28)
    fixed(71,5,6,4)
    fixed(71,6,2)
    fixed(72,6,0,35,0)
    for id,binding in [(13,0),(14,1),(15,2)]:
        fixed(71,id,34,0);fixed(71,id,33,binding)
    # Check all type relationships, zero struct-member offset, no other
    # scalar/vector classes or hidden memory declarations.
    for op,args in [(19,(1,)),(21,(2,32,0)),(23,(3,2,3)),(32,(4,1,3)),
                    (29,(5,2)),(30,(6,5)),(32,(7,12,6)),(32,(8,12,2)),(33,(9,1))]:
        fixed(op,*args);define(args[0])
    fixed(43,2,10,0);define(10)
    literal_ids={}
    for i,(code,x,y) in enumerate(program):
        if code=="L":
            typ,id,c=take(43,3)
            require(typ==2 and c==x,"literal mismatch")
            define(id);literal_ids[i]=id
    fixed(59,4,12,1);define(12)
    for id in (13,14,15):
        fixed(59,7,id,12);define(id)
    fixed(54,1,16,0,9);define(16)
    fixed(248,17);define(17)
    fixed(61,3,18,12);define(18)
    fixed(81,2,19,18,0);define(19)
    values=[]
    for i,(code,x,y) in enumerate(program):
        if code in ("A","B"):
            typ,ptr,base,member,index=take(65,5)
            require((typ,base,member,index)==(8,13 if code=="A" else 14,10,19),"input address/identity")
            define(ptr)
            typ,result,p=take(61,3)
            require((typ,p)==(2,ptr),"input load")
            define(result)
        elif code=="L":
            result=literal_ids[i]
        else:
            require(code in ("ADD","SUB","MUL") and 0<=x<i and 0<=y<i,"SSA instruction")
            opcode={"ADD":128,"SUB":130,"MUL":132}[code]
            typ,result,left,right=take(opcode,4)
            require((typ,left,right)==(2,values[x],values[y]),"arithmetic operands")
            define(result)
        values.append(result)
    typ,ptr,base,member,index=take(65,5)
    require((typ,base,member,index)==(8,15,10,19),"output address")
    define(ptr)
    require(values,"empty output")
    fixed(62,ptr,values[-1])
    fixed(253);fixed(56)
    require(cursor==len(instr),"unexpected trailing instruction")
    require(bound==max(defined)+1,"noncanonical ID bound")
    return len(instr)

def read_programs(directory):
    programs=collections.defaultdict(list)
    with (directory/"ops.csv").open() as f:
        for row in csv.DictReader(f):
            k,i,x,y=(int(row[n]) for n in ("kernel","index","x","y"))
            require(i==len(programs[k]),"SSA ordering")
            programs[k].append((row["op"],x,y))
    require(set(programs)==set(range(24)), "corpus")
    return programs

def mutation(raw,opcode,operand,value):
    words=list(struct.unpack(f"<{len(raw)//4}I",raw))
    i=5
    while i<len(words):
        n,code=words[i]>>16,words[i]&65535
        if code==opcode:
            if operand==-1: words[i]=(n<<16)|value
            else: words[i+1+operand]=value
            return struct.pack(f"<{len(words)}I",*words)
        i+=n
    raise ValueError("no target for mutation")
def main(directory):
    programs=read_programs(directory)
    counts={}
    for k,program in programs.items():
        counts[k]=check_module((directory/f"kernel-{k}.spv").read_bytes(),program)
    sample=(directory/"kernel-6.spv").read_bytes()
    cases=[mutation(sample,128,-1,130),mutation(sample,16,2,32),
           mutation(sample,65,2,14),mutation(sample,62,1,20),
           mutation(sample,43,2,1),sample+b"\x00\x00\x00\x00"]
    for bad in cases:
        try:check_module(bad,programs[6])
        except ValueError:pass
        else:raise ValueError("accepted altered module")
    print(json.dumps({"modules":len(counts),"instructions":sum(counts.values()),"rejected_mutations":len(cases),
                      "scope":"complete structural correspondence of this bootstrap SSA corpus to the fixed SPIR-V compute ABI; not general SPIR-V or machine-instruction verification"},indent=2))
if __name__=="__main__":main(Path(sys.argv[1]))
