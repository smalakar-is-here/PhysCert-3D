"""uiu (i2m/truth): true weights of the household objects from the authors' sheet, pounds -> kg.  python make_truth_i2m.py weights.csv ../house_ids.json truth.json"""
import csv,json,re,sys
R=list(csv.reader(open(sys.argv[1],encoding="utf-8")));assert R[0][1].strip().lower().startswith("true weight")
T={re.sub(r"[^a-z0-9 ]","",r[0].lower()).strip().replace(" ","_"):float(r[1])*.45359237 for r in R[1:] if r and r[0]}
O={re.sub(r"_\d+\.\w+$","",f) for f in json.load(open(sys.argv[2]))};assert set(T)==O and len(T)==56,(sorted(set(T)^O),len(T));json.dump(T,open(sys.argv[3],"w"),indent=0);print(len(T),"objects, all names match, kg from",min(T.values()),"to",max(T.values()))
