def detect_format(text):
    """Accept one original payroll format; skip explicit Silae annexes."""
    formats=set()
    for page in text.split("\f"):
        if not page.strip():
            continue
        if "##BULANX##" in page or "ANNEXE AU BULLETIN DE SALAIRE" in page:
            continue
        if "##BULLETIN##" in page or ("A déduire" in page and "Charges patronales" in page and "BULLETIN DE SALAIRE" in page):
            formats.add("Silae")
        elif "Montant salarial" in page and "Mt patronal" in page:
            formats.add("Quadra")
        else:
            return None
    return next(iter(formats)) if len(formats)==1 else None
