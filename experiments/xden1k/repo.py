import urllib.request,json,io,tarfile,os
H={"User-Agent":"python-dataset-fetch"}
g=lambda u:urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=40).read()
r=json.loads(g("https://api.github.com/repos/MEULIEN/PRISM"));print({k:r.get(k) for k in("created_at","pushed_at","size","stargazers_count","default_branch")},(r.get("license") or {}).get("spdx_id"))
c=json.loads(g("https://api.github.com/repos/MEULIEN/PRISM/commits?per_page=1"))[0];print(c["sha"],c["commit"]["committer"]["date"])
b=g(f"https://codeload.github.com/MEULIEN/PRISM/tar.gz/{c['sha']}");os.makedirs("prism_ref",exist_ok=True)
t=tarfile.open(fileobj=io.BytesIO(b));t.extractall("prism_ref",filter="data")
for m in t.getmembers():
    if m.isfile() and m.size>0: print(m.size,"/".join(m.name.split("/")[1:]))
