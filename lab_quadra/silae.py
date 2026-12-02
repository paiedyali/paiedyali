"""Silae V1: printed payroll only; uncertain allocations remain explicit."""
import re
import subprocess
import unicodedata
from decimal import Decimal, ROUND_HALF_UP
from collections import defaultdict

NUM = re.compile(r"(?<![\w.])(?:-\s*)?\d+(?: \d{3})*\.\d{2,4}(?!\d)")
def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKD",s.lower()) if not unicodedata.combining(c))
def dec(s):
    return Decimal(s.replace(" ",""))
def cents(s):
    return int((dec(s)*100).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
def amounts(s):
    return list(NUM.finditer(s))
def group(label,section):
    v=norm(label)
    if "exonerations de cotisations employeur" in v:return "REDUCTION_MIXTE"
    if "exoneration sociale" in v:return "URSSAF"
    if "incap" in v and "deces" in v:return "PREVOYANCE"
    if "complementaire" in v and "sante" in v:return "MUTUELLE"
    if "securite sociale" in v or v.startswith(("accidents du travail","famille","assurance chomage","chomage","csg","crds")):return "URSSAF"
    if v.startswith(("complementaire tranche","apec","ceg","cet")) or (section=="retraite" and "complementaire" in v):return "RETRAITE"
    return None

def parse(path):
    txt=subprocess.check_output(["pdftotext","-layout",str(path),"-"],timeout=30).decode("utf8")
    return parse_text(txt)

def parse_text(txt):
    found={};errors=[]
    for n,p in enumerate(txt.split("\f"),1):
        if not p.strip():continue
        if "##BULANX##" in p or "ANNEXE AU BULLETIN DE SALAIRE" in p:continue
        if "BULLETIN DE SALAIRE" not in p:
            errors.append("Page non identifiée "+str(n));continue
        s=re.search(r"Siret\s*:\s*(\d{14})",p)
        d=re.search(r"P[ée]riode\s*:\s*([^\n]+)",p)
        m=re.search(r"Matricule\s*:\s*(\w+)",p)
        h=next((x for x in p.splitlines() if "A déduire" in x and "Charges patronales" in x),None)
        if not all((s,d,m,h)):
            errors.append("En-tête incomplet page "+str(n));continue
        key=(s[1],d[1].strip(),m[1])
        q=dict(period=key[1],mat=key[2],nom=None,company=None,pages=[n],lines=[],unknown=[],brut=None,pat=None,net=None,pas=None,cout=None,q_layout=False,net_before_tax=None,net_source=None,estimated_split=None,collector_ambiguity=True)
        meta=re.search(r"##BULLETIN##[^#]+##[^#]+##([^#]+)##([^#]+)##",p)
        if meta:q["nom"]=meta[1]+" "+meta[2]
        sal_edge=h.index("A déduire")-5
        pat_edge=h.index("Charges patronales")-16
        pay_edge=h.index("A payer")-5
        active=False;section="";printed_sal=None
        for line in p.splitlines():
            v=norm(line.strip()); nums=amounts(line)
            if v.startswith("salaire brut") and nums:
                q["brut"]=cents(nums[-1].group());active=True;continue
            if v.startswith("total des cotisations et contributions"):
                if len(nums)==2:printed_sal=cents(nums[0].group());q["pat"]=cents(nums[1].group())
                active=False;continue
            if v.startswith("net a payer avant impot") and nums:q["net_before_tax"]=cents(nums[-1].group())
            if v.startswith("net paye") and nums:q["net"]=cents(nums[0].group());q["net_source"]="bulletin"
            if v.startswith("impot sur le revenu preleve a la source") and len(nums)>=3:q["pas"]=cents(nums[-1].group())
            if v.startswith("mensuel") and len(nums)>=6:
                q["cout"]=cents(nums[-3].group())
            if not active:continue
            if not nums:
                if v in ("sante","retraite"):section=v
                continue
            label=line[:nums[0].start()].strip()
            sal=[a for a in nums if sal_edge<=a.start()<pay_edge and len(a.group().split(".")[-1])==2]
            pat=[a for a in nums if a.start()>=pat_edge and len(a.group().split(".")[-1])==2]
            # Patronal bases and rates may start before the heading; last value is the amount.
            if not sal and not pat:continue
            item=dict(code="SILAE",label=label,base=cents(nums[-3].group()) if len(nums)>=3 and pat else None,rate=str(dec(nums[-2].group())) if len(nums)>=3 and pat else None,sal=cents(sal[-1].group()) if sal else 0,pat=cents(pat[-1].group()) if pat else 0,page=n)
            g=group(label,section)
            if g:item["group"]=g;q["lines"].append(item)
            else:q["unknown"].append(item)
        groups=defaultdict(lambda:[0,0])
        for x in q["lines"]+q["unknown"]:
            g=x.get("group","A_QUALIFIER")
            groups[g][0]+=x["sal"];groups[g][1]+=x["pat"]
        # The convention and printed rates can resolve some grouped rows.
        transport="transports routiers" in norm(p)
        fastfood="restauration rapide" in norm(p)
        btp=any(t in norm(p) for t in ("batiment","travaux publics"))
        syntec="bureaux d etudes" in norm(p).replace("’"," ").replace("'"," ") or "syntec" in norm(p)
        auto="automobile" in norm(p)
        proprete="proprete et services associes" in norm(p)
        for x in list(q["unknown"]):
            standard=x["rate"] in {"1.6460","2.6460"} or (x["rate"]=="1.6300" and not any("chomage" in norm(a["label"]) for a in q["lines"]))
            syntec_bundle=syntec and x["rate"] in {"1.6960","1.5960","1.6800","0.1000"}
            btp_bundle=btp and x["rate"] in {"1.1860","1.3300","2.3300","2.5000"}
            auto_bundle=auto and x["rate"] in {"2.1460","3.1460"}
            if norm(x["label"]).startswith("autres contributions dues") and (standard or syntec_bundle or btp_bundle or auto_bundle) and x["sal"]==0 and x["base"] is not None and x["base"]>0:
                ta=0 if x["rate"] in {"0.1000","1.1860"} else int((Decimal(x["base"])*Decimal("0.0009")).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
                other=0
                if auto_bundle:other=int((Decimal(x["base"])*Decimal("0.005")).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
                if syntec_bundle and x["rate"]!="0.1000":other=int((Decimal(x["base"])*Decimal("0.0005")).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
                if btp_bundle and x["rate"]=="1.1860":other=int((Decimal(x["base"])*Decimal("0.0087")).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
                if btp_bundle and x["rate"]=="2.5000":other=int((Decimal(x["base"])*Decimal("0.0087")).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
                if 0<=ta+other<=x["pat"]:
                    groups["A_QUALIFIER"][1]-=x["pat"]
                    groups["URSSAF"][1]+=x["pat"]-other
                    groups["AUTRES"][1]+=other
                    q["unknown"].remove(x)
                    q["lines"].append(dict(x,group="URSSAF",pat=x["pat"]-ta-other))
                    if other:q["lines"].append(dict(x,group="AUTRES",pat=other))
                    q["lines"].append(dict(x,group="URSSAF",label="Solde taxe apprentissage (estimé)",pat=ta))
                    continue
            if "cot. statutaires" in norm(x["label"]) and ((auto and (x["rate"] in {"0.0800","1.3300"} or (x["rate"] is None and x["sal"]==100 and x["pat"]==100))) or (proprete and x["rate"]=="0.1600") or (syntec and x["rate"]=="0.0200" and x["sal"]==0) or (btp and (x["rate"] in {"20.2000","0.1100","0.4000"} or (x["rate"]=="20.6000" and "batiment (etam)" in norm(p))) and x["sal"]==0)):
                groups["A_QUALIFIER"][0]-=x["sal"];groups["A_QUALIFIER"][1]-=x["pat"]
                groups["AUTRES"][0]+=x["sal"];groups["AUTRES"][1]+=x["pat"]
                q["unknown"].remove(x)
                q["lines"].append(dict(x,group="AUTRES"))
                continue
            if "cot. statutaires" in norm(x["label"]) and ((transport and x["rate"]=="0.5250") or (fastfood and x["rate"]=="0.0500")):
                # Exact total preserved; split conventional bundle using
                # observed gross and the reference convention rates.
                gross=q["brut"]
                if gross is None or gross<=0:continue
                rate=Decimal("0.005") if transport else Decimal("0.0001")
                other=int((Decimal(gross)*rate).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
                if other<0 or other>x["pat"]:continue
                groups["A_QUALIFIER"][0]-=x["sal"];groups["A_QUALIFIER"][1]-=x["pat"]
                groups["PREVOYANCE"][0]+=x["sal"];groups["PREVOYANCE"][1]+=x["pat"]-other
                groups["AUTRES"][1]+=other
                q["unknown"].remove(x)
                q["lines"].append(dict(x,group="PREVOYANCE",pat=x["pat"]-other))
                q["lines"].append(dict(x,group="AUTRES",sal=0,pat=other))
        # Estimate only the portion for which the observed pension rate
        # and a single reduction line support a transparent approximation.
        mixed=groups.get("REDUCTION_MIXTE")
        rates={Decimal(x["rate"]) for x in q["lines"] if norm(x["label"]).startswith("complementaire tranche 1") and x["rate"] is not None}
        if mixed and mixed[0]==0 and len(rates)==1 and "2026" in q["period"]:
            rate=next(iter(rates))
            if rate==Decimal("6.22") and any(norm(x["label"]).startswith("complementaire tranche 2") for x in q["lines"]):
                rate=Decimal("6.01")
            if Decimal("0")<rate<=Decimal("6.01"):
                red=mixed[1]
                # Hours printed on earning rows, never annual footer.
                hs=Decimal("0")
                for row in p.splitlines():
                    v=norm(row.strip())
                    if v.startswith(("heures mensuelles majorees","heures supplementaires","absence pour entree/sortie, heures majorees")):
                        vals=amounts(row)
                        if vals:hs+=dec(vals[0].group())
                # 1.50 is an explicit small-employer assumption, not a certified payment.
                deduction=int((max(hs,Decimal("0"))*150).quantize(Decimal("1"),rounding=ROUND_HALF_UP)) if red<0 else 0
                deduction=min(deduction,max(0,-red))
                ret=int((Decimal(red+deduction)*rate/(Decimal("33.8")+rate)).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
                if btp and ret<0:
                    ret=max(ret,-sum(x["pat"] for x in q["lines"] if norm(x["label"]).startswith("complementaire tranche 1")))
                groups["RETRAITE"][1]+=ret
                groups["URSSAF"][1]+=red-ret
                del groups["REDUCTION_MIXTE"]
                q["estimated_split"]={"total":-red,"urssaf":-(red-ret),"retraite":-ret}
                q["split_method"]="Silae 2026 : taux T1 imprimé, FNAL présumé ; déduction HS estimée à 1,50 EUR/h si heures visibles"
                q["observed_t1_rate"]=str(rate)
        q["groups"]=dict(groups)
        q["delta"]=None if q["pat"] is None else sum(a[1] for a in groups.values())-q["pat"]
        q["sal_delta"]=None if printed_sal is None else sum(a[0] for a in groups.values())-printed_sal
        if q["sal_delta"] is None or abs(q["sal_delta"])>1:errors.append("Total salarial non rapproché page "+str(n))
        if q["net"]==q["net_before_tax"] and q["net"] is not None and q["pas"] is None:q["pas"]=0
        if key in found:
            old=found[key]
            signature=lambda x: (x["brut"],x["pat"],x["net"],x["pas"],x["cout"],[(a["label"],a["sal"],a["pat"]) for a in x["lines"]+x["unknown"]])
            if signature(old)!=signature(q):errors.append("Bulletins différents pour matricule "+key[2])
            else:old["pages"].append(n)
        else:found[key]=q
    return found,errors
