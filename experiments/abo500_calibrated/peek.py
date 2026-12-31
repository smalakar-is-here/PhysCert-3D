import urllib.request, json, collections
B="https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/"
for c in ("Home_and_Kitchen","Office_Products","Patio_Lawn_and_Garden"):
    try:
        r=urllib.request.urlopen(urllib.request.Request(B+f"meta_{c}.jsonl",headers={"Range":"bytes=0-25000000","User-Agent":"python"}),timeout=30); size=r.headers.get("Content-Range"); b=r.read(); L=b.split(b"\n")[:-1]; n=w=d=im=0; k=collections.Counter(); ex=None
        for l in L:
            q=json.loads(l); D=q.get("details") or {}; D=json.loads(D) if isinstance(D,str) else D; n+=1; hw="Item Weight" in D; hd=any("Dimensions" in x for x in D); w+=hw; d+=hd and hw; im+=bool(q.get("images")) and hw and hd; k.update(D.keys())
            if hw and hd and ex is None: ex={x:D[x] for x in D if "Weight" in x or "Dimen" in x}; ex["asin"]=q.get("parent_asin")
        print(c,size,"rows",n,"weight",w,"weight+dims",d,"+image",im,ex)
    except Exception as e: print(c,repr(e)[:200])
