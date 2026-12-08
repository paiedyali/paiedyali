"""PDF client report for PaieDyali Entreprise laboratory.

Only called once payslip contributions and employer totals reconcile.
All monetary inputs are integer cents.
"""
from io import BytesIO
from math import cos, sin, radians
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, KeepTogether, PageBreak, Flowable

NAVY = colors.HexColor("#15354A")
TEAL = colors.HexColor("#117A75")
LIGHT = colors.HexColor("#EDF5F5")
GRAY = colors.HexColor("#64748B")
LABELS = ["URSSAF", "Retraite", "Prévoyance", "Mutuelle", "Autres"]
KEYS = ["URSSAF", "RETRAITE", "PREVOYANCE", "MUTUELLE", "AUTRES"]


def fmt(amount):
    return f"{amount/100:,.2f}".replace(",", " ").replace(".", ",") + " €"


def percent(amount, base):
    return (f"{amount * 100 / base:.2f}".replace(".", ",") + " %") if base > 0 else "-"


class Dashboard(Flowable):
    """Vector dashboard; signed amounts never represented by a misleading pie."""
    def __init__(self, cost, gross, net, social, pas, groups):
        Flowable.__init__(self)
        self.width=168*mm
        self.height=177*mm
        self.values=(cost,gross,net,social,pas)
        self.groups=groups

    def draw(self):
        c=self.canv
        w=self.width
        cost,gross,net,social,pas=self.values
        def label(x,y,value,size=10,color=NAVY,bold=False):
            c.setFillColor(color)
            c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
            c.drawString(x,y,value)
        def card(x,y,width,height,caption,amount,dark=False):
            c.setFillColor(NAVY if dark else colors.HexColor("#F1F5F9"))
            c.roundRect(x,y,width,height,9,stroke=0,fill=1)
            label(x+13,y+height-19,caption,9,colors.white if dark else GRAY)
            value=fmt(amount)
            size=30 if dark else 19
            from reportlab.pdfbase.pdfmetrics import stringWidth
            while stringWidth(value,"Helvetica-Bold",size)>width-26 and size>9:
                size-=1
            label(x+13,y+13,value,size,colors.white if dark else NAVY,True)
        card(0,425,w,70,"Coût global employeur du mois",cost,True)
        cw=(w-12)/2
        card(0,354,cw,59,"Masse salariale brute",gross)
        card(cw+12,354,cw,59,"Salaires nets à verser",net)
        card(0,283,cw,59,"Cotisations sociales du mois",social)
        card(cw+12,283,cw,59,"Prélèvement à la source",pas)
        label(0,257,"Répartition des cotisations sociales",13,NAVY,True)
        palette=[NAVY,colors.HexColor("#6495C7"),colors.HexColor("#D4A343"),colors.HexColor("#B8C5D0"),TEAL]
        values=[self.groups[k] for k in KEYS]
        valid_chart=social>0 and all(v>=0 for v in values) and sum(values)==social
        if valid_chart:
            start=90
            for value,color in zip(values,palette):
                if value:
                    angle=360*value/social
                    c.setFillColor(color)
                    c.wedge(46,94,178,226,start,angle,stroke=0,fill=1)
                    start+=angle
            c.setFillColor(colors.white)
            c.circle(112,160,42,stroke=0,fill=1)
            # Reserve a ring for every nonzero percentage, without leader lines.
            # Cut at the largest angular gap, then separate nearby labels.
            labels=[]
            start=90
            ink=[NAVY,colors.HexColor("#376991"),colors.HexColor("#926813"),colors.HexColor("#64748B"),TEAL]
            for value,color in zip(values,ink):
                angle=360*value/social
                if value:
                    labels.append(((start+angle/2)%360,value,color))
                start+=angle
            labels.sort()
            if len(labels)>1:
                gaps=[(labels[(i+1)%len(labels)][0]-labels[i][0])%360 for i in range(len(labels))]
                cut=(max(range(len(gaps)),key=gaps.__getitem__)+1)%len(labels)
                labels=labels[cut:]+labels[:cut]
            placed=[]
            for angle,value,color in labels:
                if placed:
                    while angle<placed[-1][0]:
                        angle+=360
                placed.append((angle,value,color))
            # 34 degrees ensures separation even on the short axis.
            adjusted=[]
            for angle,value,color in placed:
                adjusted.append(max(angle,adjusted[-1]+34) if adjusted else angle)
            if adjusted:
                shift=sum(x-p[0] for x,p in zip(adjusted,placed))/len(adjusted)
                for angle,(_,value,color) in zip(adjusted,placed):
                    middle=radians(angle-shift)
                    c.setFillColor(color)
                    c.setFont("Helvetica-Bold",9)
                    share=100*value/social
                    share_text="<0,1 %" if share<0.05 else f"{share:.1f}".replace(".",",")+" %"
                    c.drawCentredString(112+96*cos(middle),157+84*sin(middle),share_text)
            c.setFillColor(NAVY)
            c.setFont("Helvetica-Bold",12)
            c.drawCentredString(112,162,fmt(social))
            c.setFont("Helvetica",9)
            c.drawCentredString(112,147,"Cotisations")
        else:
            label(12,176,"Graphique non applicable",10,GRAY)
            label(12,159,"Montants signés : voir le détail.",9,GRAY)
        for i,(name,value,color) in enumerate(zip(LABELS,values,palette)):
            y=222-i*29
            c.setFillColor(color)
            c.roundRect(242,y-2,9,9,2,stroke=0,fill=1)
            label(259,y,name,10)
            c.setFillColor(NAVY)
            c.setFont("Helvetica-Bold",10)
            c.drawRightString(w-2,y,fmt(value))
        c.setFillColor(LIGHT)
        c.roundRect(0,0,w,60,9,stroke=0,fill=1)
        label(13,40,"Total à verser aux organismes et à la DGFiP",10,TEAL)
        label(13,13,fmt(social+pas),23,TEAL,True)


def make_report(siret, period, employees, estimated=False, company_name=None, provisional=False):
    """Return the PDF bytes; employees include cost, gross, net, groups and contribution totals."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=17*mm,
                            leftMargin=17*mm, topMargin=18*mm, bottomMargin=19*mm,
                            title="PaieDyali Entreprise - Synthèse de paie",
                            author="PaieDyali Entreprise")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="PDTitle", parent=styles["Title"],
                 textColor=NAVY, fontName="Helvetica-Bold", fontSize=19, leading=24,
                 spaceAfter=6))
    styles.add(ParagraphStyle(name="PDSection", parent=styles["Heading2"],
                 textColor=NAVY, fontName="Helvetica-Bold", fontSize=12, leading=15,
                 spaceBefore=13, spaceAfter=6, keepWithNext=True))
    styles.add(ParagraphStyle(name="PDSmall", parent=styles["Normal"],
                 fontName="Helvetica", fontSize=8, leading=11, textColor=GRAY))
    styles.add(ParagraphStyle(name="PDCell", parent=styles["Normal"],
                 fontName="Helvetica", fontSize=8, leading=10))
    styles.add(ParagraphStyle(name="PDCellRight", parent=styles["PDCell"], alignment=TA_RIGHT))
    styles.add(ParagraphStyle(name="PDCellHead", parent=styles["PDCell"],
                 fontName="Helvetica-Bold", textColor=colors.white))
    styles.add(ParagraphStyle(name="PDCellHeadRight", parent=styles["PDCellHead"],
                 alignment=TA_RIGHT))
    story = []
    P = lambda value, sty="PDCell": Paragraph(escape(str(value)), styles[sty])
    story += [Paragraph("PaieDyali Entreprise", styles["PDTitle"]),
              Paragraph("Votre entreprise en chiffres", styles["PDSection"])]
    if company_name:
        story.append(Paragraph("Entreprise : "+escape(str(company_name)), styles["Normal"]))
    story += [Paragraph("Période : " + escape(str(period)) + ("  |  SIREN : " if len(str(siret))==9 else "  |  SIRET : ") + escape(str(siret)),
                        styles["PDSmall"]), Paragraph(str(len(employees))+" salarié(s) analysé(s)", styles["PDSmall"]), Spacer(1, 5*mm)]

    cost = sum(e["cost"] for e in employees)
    net = sum(e["net"] for e in employees)
    gross = sum(e["gross"] for e in employees)
    sal = sum(e["sal"] for e in employees)
    pat = sum(e["pat"] for e in employees)
    social = sal + pat
    pas = sum(e["pas"] for e in employees)
    annual_ta = sum(e.get("annual_ta",0) for e in employees)
    overall = social + pas - annual_ta

    def table(rows, widths, header=True, total=False):
        t = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
        cmd=[("VALIGN", (0,0), (-1,-1), "MIDDLE"),
             ("LEFTPADDING", (0,0), (-1,-1), 8),
             ("RIGHTPADDING", (0,0), (-1,-1), 7),
             ("TOPPADDING", (0,0), (-1,-1), 6),
             ("BOTTOMPADDING", (0,0), (-1,-1), 6),
             ("LINEBELOW", (0,0), (-1,-1), 0.3, colors.HexColor("#D9E3E7"))]
        if header:
            cmd += [("BACKGROUND", (0,0), (-1,0), NAVY),
                    ("TEXTCOLOR", (0,0), (-1,0), colors.white)]
        if total:
            cmd += [("BACKGROUND", (0,-1), (-1,-1), LIGHT),
                    ("LINEABOVE", (0,-1), (-1,-1), 0.6, TEAL)]
        t.setStyle(TableStyle(cmd))
        return t

    company_groups={k:[0,0] for k in KEYS}
    for e in employees:
        for k in KEYS:
            a,b=e["groups"].get(k,(0,0))
            company_groups[k][0]+=a
            company_groups[k][1]+=b

    monthly_cost=cost-annual_ta
    monthly_social=social-annual_ta
    monthly_groups={k:sum(company_groups[k])-(annual_ta if k=="URSSAF" else 0) for k in KEYS}
    story.append(Dashboard(monthly_cost,gross,net,monthly_social,pas,monthly_groups))
    difference=monthly_cost-(net+monthly_social+pas)
    if difference:
        story.append(Paragraph("Écart entre coût employeur et net + cotisations + PAS : "+escape(fmt(difference))+". Autres éléments de paie possibles (frais, acomptes, avantages en nature).",styles["PDSmall"]))
    if provisional or estimated:
        story.append(Paragraph("Ventilation indicative : consulter les points de contrôle et les détails.",styles["PDSmall"]))
    story.append(Paragraph("Montants issus des bulletins de la période. Les dates de règlement dépendent des échéances propres à chaque organisme.",styles["PDSmall"]))
    story.append(PageBreak())

    if provisional:
        story.append(Paragraph("Ventilation indicative : Autres peut inclure des cotisations à qualifier ou une réduction générale non répartie. Ne pas utiliser comme état de règlement.",styles["PDSmall"]))
    story.append(Paragraph("Répartition des cotisations par organisme",styles["PDSection"]))
    rows=[[P("Organisme","PDCellHead")]+[P(x,"PDCellHeadRight") for x in ["Montant","Part"]]]
    for k,label in zip(KEYS,LABELS):
        amount=monthly_groups[k]
        rows.append([P(label),P(fmt(amount),"PDCellRight"),P(percent(amount,monthly_social),"PDCellRight")])
    rows.append([P("TOTAL COTISATIONS DU MOIS"),P(fmt(monthly_social),"PDCellRight"),P(percent(monthly_social,monthly_social),"PDCellRight")])
    if annual_ta:
        rows.append([P("Solde TA annuel (hors mois)"),P(fmt(annual_ta),"PDCellRight"),P("-","PDCellRight")])
    rows.append([P("DGFiP - PAS"),P(fmt(pas),"PDCellRight"),P("-","PDCellRight")])
    rows.append([P("TOTAL À VERSER (MENSUEL + PAS)"),P(fmt(overall),"PDCellRight"),P("-","PDCellRight")])
    story.append(table(rows,[90*mm,46*mm,32*mm],total=True))

    story.append(Paragraph("Détail des salariés — synthèse mensuelle",styles["PDSection"]))
    compact=ParagraphStyle(name="PDCompact",parent=styles["PDCell"],fontSize=7,leading=9,alignment=TA_RIGHT)
    compact_head=ParagraphStyle(name="PDCompactHead",parent=styles["PDCellHeadRight"],fontSize=7,leading=9)
    styles.add(compact)
    styles.add(compact_head)
    def compact_table(rows,widths):
        t=table(rows,widths,total=True)
        t.setStyle(TableStyle([("LEFTPADDING",(0,0),(-1,-1),3),("RIGHTPADDING",(0,0),(-1,-1),3)]))
        return t
    ordered=sorted(employees,key=lambda x:x["cost"]-x.get("annual_ta",0),reverse=True)
    rows=[[P("Salarié","PDCellHead")]+[P(x,"PDCompactHead") for x in
            ["Brut","Net à verser","Cotisations sociales","PAS","Coût employeur","Part du coût"]]]
    for e in ordered:
        annual=e.get("annual_ta",0)
        values=[fmt(e["gross"]),fmt(e["net"]),fmt(e["sal"]+e["pat"]-annual),fmt(e["pas"]),
                fmt(e["cost"]-annual),percent(e["cost"]-annual,monthly_cost)]
        rows.append([P(str(e["name"])+" - "+str(e["mat"]))]+[P(x,"PDCompact") for x in values])
    rows.append([P("TOTAL")]+[P(x,"PDCompact") for x in
                 [fmt(gross),fmt(net),fmt(monthly_social),fmt(pas),fmt(monthly_cost),percent(monthly_cost,monthly_cost)]])
    story.append(compact_table(rows,[34*mm,22*mm,22*mm,24*mm,18*mm,27*mm,21*mm]))
    story.append(Paragraph("Coûts et cotisations mensuels hors solde TA annuel.",styles["PDSmall"]))
    story.append(Paragraph("Cotisations par salarié et par organisme",styles["PDSection"]))
    rows=[[P("Salarié","PDCellHead")]+[P(x,"PDCompactHead") for x in LABELS+["Total social"]]]
    for e in ordered:
        annual=e.get("annual_ta",0)
        values=[fmt(sum(e["groups"].get(k,(0,0)))-(annual if k=="URSSAF" else 0)) for k in KEYS]
        rows.append([P(str(e["name"])+" - "+str(e["mat"]))]+[P(x,"PDCompact") for x in values+[fmt(e["sal"]+e["pat"]-annual)]])
    rows.append([P("TOTAL")]+[P(fmt(monthly_groups[k]),"PDCompact") for k in KEYS]+[P(fmt(monthly_social),"PDCompact")])
    story.append(compact_table(rows,[36*mm,22*mm,22*mm,22*mm,22*mm,20*mm,24*mm]))
    story.append(Paragraph("Cotisations salariales et patronales cumulées, hors PAS et solde TA annuel. Les ventilations estimatives restent indicatives.",styles["PDSmall"]))
    if annual_ta:
        story.append(Paragraph("Solde TA annuel isolé : "+fmt(annual_ta)+". Il figure dans le détail individuel et le récapitulatif par organisme.",styles["PDSmall"]))
    
    for e in sorted(employees,key=lambda x:x["cost"]-x.get("annual_ta",0),reverse=True):
        subtotal=e["sal"]+e["pat"]
        employee_ta=e.get("annual_ta",0)
        with_pas=subtotal+e["pas"]-employee_ta
        section=[Paragraph(escape(e["name"]+" - Matricule "+str(e["mat"])),styles["PDSection"])]
        if e is sorted(employees,key=lambda x:x["cost"]-x.get("annual_ta",0),reverse=True)[0]:
            section.insert(0,Paragraph("Détail par salarié",styles["PDSection"]))
        section.append(table([
            [P("Coût employeur mensuel","PDCellHeadRight"),P("Part du coût","PDCellHeadRight"),
             P("Brut","PDCellHeadRight"),P("Net à verser","PDCellHeadRight"),P("Cotisations sociales du mois","PDCellHeadRight")],
            [P(fmt(e["cost"]-employee_ta),"PDCellRight"),
             P(percent(e["cost"]-employee_ta,monthly_cost),"PDCellRight"),
             P(fmt(e["gross"]),"PDCellRight"),P(fmt(e["net"]),"PDCellRight"),
             P(fmt(subtotal-employee_ta),"PDCellRight")],
        ],[38*mm,28*mm,32*mm,32*mm,38*mm]))
        section.append(Spacer(1,3*mm))
        details=[[P("Organisme","PDCellHead")]+[P(x,"PDCellHeadRight") for x in ["Montant","Part"]]]
        for k,label in zip(KEYS,LABELS):
            amount=sum(e["groups"].get(k,(0,0)))-(employee_ta if k=="URSSAF" else 0)
            details.append([P(label),P(fmt(amount),"PDCellRight"),P(percent(amount,subtotal-employee_ta),"PDCellRight")])
        details.append([P("TOTAL COTISATIONS DU MOIS"),P(fmt(subtotal-employee_ta),"PDCellRight"),P(percent(subtotal-employee_ta,subtotal-employee_ta),"PDCellRight")])
        if employee_ta:
            details.append([P("Solde TA annuel (hors mois)"),P(fmt(employee_ta),"PDCellRight"),P("-","PDCellRight")])
        details.append([P("DGFiP - PAS"),P(fmt(e["pas"]),"PDCellRight"),P("-","PDCellRight")])
        details.append([P("TOTAL À VERSER (MENSUEL + PAS)"),P(fmt(with_pas),"PDCellRight"),P("-","PDCellRight")])
        section.append(table(details,[90*mm,46*mm,32*mm],total=True))
        section.append(Spacer(1,3*mm))
        story.append(KeepTogether(section))

    story += [Spacer(1, 8*mm),
              Paragraph("Les parts des salariés sont calculées sur le coût global employeur. "
              "Les parts des organismes sont calculées sur les cotisations du mois, hors PAS et solde TA annuel. "
              "DGFiP - PAS est un prélèvement fiscal distinct, retenu sur le salaire net.",
              styles["PDSmall"])]
    if annual_ta:
        story.append(Paragraph("Solde TA comptabilisé ce mois : "+fmt(annual_ta)+". Paiement annuel en mai N+1 ; compris dans les charges, hors total mensuel.",styles["PDSmall"]))
    if estimated:
        story.append(Paragraph("Ventilation URSSAF / retraite estimée à partir des bulletins. "
            "Document de gestion indicatif, ne constitue pas un état officiel de règlement.",
            styles["PDSmall"]))
    else:
        story.append(Paragraph("Document de synthèse de gestion établi à partir des bulletins "
            "importés. Ne remplace pas les états officiels des organismes.",styles["PDSmall"]))

    # Keep accounting control figures available without crowding the employer dashboard.
    story.append(Paragraph("Annexe technique — contrôle des cotisations",styles["PDSection"]))
    technical_intro=Paragraph("Montants comptabilisés sur les bulletins, solde TA annuel inclus. Réservé au rapprochement comptable.",styles["PDSmall"])
    technical_intro.keepWithNext=True
    story.append(technical_intro)
    technical_rows=[[P("Périmètre","PDCellHead"),P("Salariales","PDCellHeadRight"),P("Patronales","PDCellHeadRight"),P("Total","PDCellHeadRight")]]
    for e in ordered:
        technical_rows.append([P(str(e["name"])+" - "+str(e["mat"])),P(fmt(e["sal"]),"PDCellRight"),P(fmt(e["pat"]),"PDCellRight"),P(fmt(e["sal"]+e["pat"]),"PDCellRight")])
    technical_rows.append([P("TOTAL"),P(fmt(sal),"PDCellRight"),P(fmt(pat),"PDCellRight"),P(fmt(social),"PDCellRight")])
    story.append(table(technical_rows,[69*mm,33*mm,33*mm,33*mm],total=True))

    def footer(canvas,doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D9E3E7"))
        canvas.line(17*mm,15*mm,193*mm,15*mm)
        canvas.setFont("Helvetica",8)
        canvas.setFillColor(GRAY)
        canvas.drawString(17*mm,11*mm,"PaieDyali Entreprise - Rapport de synthèse")
        canvas.drawRightString(193*mm,11*mm,f"Page {doc.page}")
        canvas.restoreState()

    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return buffer.getvalue()
