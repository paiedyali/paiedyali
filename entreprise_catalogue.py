"""Separate test and live catalogues; no secret keys."""
from dataclasses import dataclass
import os
import json

@dataclass(frozen=True)
class Plan:
    label: str
    maximum: int
    normal: int
    launch: int
    price: str
    coupon: str

PLANS = (
    Plan("1 à 10",10,25,19,"price_1UiGO7LgH9EKc9DHP1fZOGNR","sDCjaOoT"),
    Plan("11 à 25",25,35,26,"price_1UiGW8LgH9EKc9DHxFh1HySq","paiedyali_launch_25"),
    Plan("26 à 50",50,49,37,"price_1UiGa8LgH9EKc9DH9t8dl1tM","paiedyali_launch_50"),
    Plan("51 à 100",100,79,59,"price_1UiGaALgH9EKc9DHOJXTrqpE","paiedyali_launch_100"),
    Plan("101 à 250",250,119,89,"price_1UiGaCLgH9EKc9DHwdCv7eOx","paiedyali_launch_250"),
)
PROMO_LIMIT = 100
PROMO_MONTHS = 6
PORTAL_CONFIGURATION = "bpc_1UiGdZLgH9EKc9DH2iOeSuC8"

# Public Stripe object identifiers, not API credentials.
LIVE_CATALOGUE = {"10":{"price":"price_1Uix92LpGYqpYb7gTkIHYFnI","coupon":"pd_lancement_6m_10"},"25":{"price":"price_1Uix9CLpGYqpYb7gik85qUIc","coupon":"pd_lancement_6m_25"},"50":{"price":"price_1Uix9FLpGYqpYb7gFh4Dnp9r","coupon":"pd_lancement_6m_50"},"100":{"price":"price_1Uix9HLpGYqpYb7g3sdj7Roz","coupon":"pd_lancement_6m_100"},"250":{"price":"price_1Uix9KLpGYqpYb7gewzr4cbt","coupon":"pd_lancement_6m_250"}}
LIVE_PORTAL = "bpc_1UixDPLpGYqpYb7gAoRmxoUU"

def billing_catalogue(live=False):
    if not live:
        return PLANS, PORTAL_CONFIGURATION
    config=json.loads(os.environ["ENTREPRISE_LIVE_CATALOGUE"]) if "ENTREPRISE_LIVE_CATALOGUE" in os.environ else LIVE_CATALOGUE
    plans=[]
    for p in PLANS:
        ids=config[str(p.maximum)]
        if not ids["price"].startswith("price_") or not ids["coupon"]:
            raise ValueError("Invalid live catalogue")
        plans.append(Plan(p.label,p.maximum,p.normal,p.launch,ids["price"],ids["coupon"]))
    if len({p.price for p in plans})!=len(plans) or len({p.coupon for p in plans})!=len(plans):
        raise ValueError("Duplicate live catalogue IDs")
    portal=os.environ.get("ENTREPRISE_LIVE_PORTAL", LIVE_PORTAL)
    if not portal.startswith("bpc_"):
        raise ValueError("Invalid live portal")
    return tuple(plans),portal

def plan_for_count(count):
    if type(count) is not int or count < 1:
        raise ValueError("Effectif invalide")
    return next((p for p in PLANS if count <= p.maximum), None)

def render_offer(st):
    st.subheader("Pilotez vos charges de personnel")
    st.write("À partir des bulletins PDF originaux Quadra de vos établissements rattachés au même SIREN, obtenez une synthèse des coûts employeur et des cotisations par organisme, ainsi que le détail par salarié.")
    st.markdown("**Une analyse sans ressaisie, avec des rapports PDF et des exports CSV.**")
    st.caption("URSSAF · Retraite · Prévoyance · Mutuelle · Autres cotisations")
    st.subheader("Un abonnement mensuel par SIREN")
    st.table([{"Effectif": p.label+" salariés","Lancement HT/mois*": f"{p.launch} €","Tarif normal HT/mois": f"{p.normal} €"} for p in PLANS])
    st.caption("* Offre réservée aux 100 premiers abonnements éligibles, toutes tranches confondues, pendant six mois, sous réserve de disponibilité. Tarif normal ensuite. TVA applicable en sus.")
    st.write("Au-delà de 250 salariés : devis sur demande à contact@paiedyali.fr.")
    st.write("Analyses illimitées dans la tranche d’effectif total souscrite, sans période d'essai. Résiliation à la fin de la période mensuelle payée.")
    st.info("Version pilote : ouverture commerciale et inscription publique non disponibles à ce stade.")
    st.caption("Les synthèses sont établies à partir des bulletins importés. Elles ne remplacent pas les états de règlement des organismes ni un audit juridique de la paie. Seuls les PDF Quadra originaux sont acceptés dans cette version.")
