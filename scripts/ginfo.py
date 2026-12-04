import sys, collections, re
from gguf import GGUFReader
tot=collections.defaultdict(int); kinds=collections.defaultdict(int)
for p in sys.argv[1:]:
    r=GGUFReader(p)
    if p==sys.argv[1]:
        for k,v in r.fields.items():
            if any(s in k for s in ("block_count","expert","context_length","head_count","embedding_length","n_ngram","ple","window","sliding")):
                try: val=v.parts[v.data[0]].tolist()
                except Exception: val="?"
                if isinstance(val,list) and len(val)>8: val=str(val[:8])+"..."
                print(k,"=",val)
    for t in r.tensors:
        n=re.sub(r"blk\.\d+\.","blk.N.",t.name)
        kinds[(n,t.tensor_type.name)]+=t.n_bytes
for (n,ty),b in sorted(kinds.items(), key=lambda x:-x[1])[:30]:
    print(f"{b/2**30:7.2f} GiB {ty:8} {n}")
