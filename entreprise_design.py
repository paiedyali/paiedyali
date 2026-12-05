"""Shared PaieDyali visual identity and public help."""
import unicodedata

CSS = """
<style>
:root { --pd-navy:#15354a; --pd-teal:#117a75; --pd-muted:#536a79; }
[data-testid="stAppViewContainer"] {background:#f6f9fa;color:#15354a;}
[data-testid="stHeader"] {background:#f6f9fa;}
[data-testid="stSidebar"] {background:#edf6f5;border-right:1px solid #dce6e9;}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label {color:#15354a;}
.block-container {max-width:1280px;padding:3rem 2.5rem 3rem;}
h1,h2,h3 {color:#15354a;letter-spacing:-.025em;}
[data-testid="stMetric"] {background:white;border:1px solid #dce6e9;border-radius:14px;padding:1.1rem;}
[data-testid="stMetricValue"] {color:#15354a;font-weight:650;font-size:clamp(1.25rem,2.5vw,2rem);}
[data-testid="stForm"] {background:white;border:1px solid #dce6e9;border-radius:16px;padding:1.3rem;}
[data-testid="stExpander"] {background:white;border-radius:12px;}
[data-testid="stFileUploader"] {background:white;border:1px solid #dce6e9;border-radius:14px;padding:1rem;}
button[kind="primary"],[data-testid="stFormSubmitButton"] button {background:#117a75!important;color:white!important;border-color:#117a75!important;border-radius:9px;}
.pd-brand {font-size:1.65rem;font-weight:800;color:#15354a;letter-spacing:-.045em;}
.pd-brand span {color:#117a75;}
.pd-kicker {color:#536a79;font-size:.72rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;}
.pd-hero {background:#15354a;color:white;border-radius:20px;padding:2rem;min-height:340px;}
.pd-hero h2 {color:white;font-size:clamp(1.7rem,3vw,2.6rem);line-height:1.15;}
.pd-hero p {color:#d3e6e8;}
.pd-demo {background:#fff;color:#15354a;border-radius:14px;padding:1.2rem;margin:1.4rem 0;}
.pd-demo strong {font-size:1.9rem;display:block;color:#15354a;}
.pd-bars {display:flex;align-items:flex-end;gap:8px;height:75px;margin:1rem 0;}
.pd-bars i {display:block;flex:1;background:#b9d9d5;border-radius:4px 4px 0 0;}
.pd-bars i:last-child {background:#117a75;}
@media(max-width:700px){.block-container{padding-top:1rem;padding-left:1rem;padding-right:1rem}.pd-hero{min-height:0;padding:1.25rem}}
[data-testid="stAppViewContainer"] {color-scheme:light;}
[data-testid="stAppViewContainer"] label,[data-testid="stAppViewContainer"] label p,[data-testid="stWidgetLabel"] p,[data-testid="stCaptionContainer"] p,[data-testid="stRadio"] p,[data-testid="stCheckbox"] p,[data-testid="stMarkdownContainer"]>p {color:#15354a;}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input {color:#15354a!important;background:#fff!important;caret-color:#117a75;}
[data-testid="stTextInput"] [data-baseweb="input"],[data-testid="stNumberInput"] [data-baseweb="input"],[data-testid="stSelectbox"] [data-baseweb="select"]>div {background:#fff!important;color:#15354a!important;border-color:#b9cbd0!important;}
[data-testid="stTextInput"] button,[data-testid="stNumberInput"] button {background:#edf6f5!important;color:#15354a!important;}
[data-testid="stRadio"] [role="radiogroup"] {gap:.65rem;flex-wrap:wrap;}
[data-testid="stRadio"] [role="radiogroup"] label {background:white;border:1px solid #dce6e9;padding:.55rem .7rem;border-radius:9px;}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {background:#edf6f5;border-color:#117a75;}
[data-testid="stFileUploaderDropzone"] {background:#edf6f5;color:#15354a;}
[data-testid="stFileUploaderDropzone"] small,[data-testid="stFileUploaderDropzone"] span {color:#15354a;}
[data-testid="stButton"] button[kind="secondary"],[data-testid="stDownloadButton"] button {background:white;color:#15354a;border-color:#b9cbd0;}
[data-testid="stMetricLabel"] p,[data-testid="stMetricLabel"] label {color:#536a79;}
[data-testid="stMarkdownContainer"] a {color:#117a75;}
.pd-hero p {color:#d3e6e8!important;}
@media(max-width:700px){.block-container{padding:1.25rem 1rem 2rem;}}
/* Explicit foreground and background for link buttons and uploader, regardless of browser theme. */
[data-testid="stFileUploaderDropzone"] button,[data-testid="stFileUploaderDropzone"] button *,[data-testid="stLinkButton"] a,[data-testid="stLinkButton"] a *,[data-testid="stLinkButton"] button,[data-testid="stLinkButton"] button * {color:#ffffff!important;}
[data-testid="stFileUploaderDropzone"] button,[data-testid="stLinkButton"] a,[data-testid="stLinkButton"] button {background:#117a75!important;border:1px solid #117a75!important;border-radius:9px;}
[data-testid="stFileUploaderDropzone"] button:hover,[data-testid="stLinkButton"] a:hover,[data-testid="stLinkButton"] button:hover {background:#0c625e!important;border-color:#0c625e!important;}
[data-testid="stButton"] button[kind="secondary"] {background:white!important;border:1px solid #b9cbd0!important;color:#15354a!important;}
[data-testid="stAlert"] p,[data-testid="stAlert"] li,[data-testid="stAlert"] strong {color:#15354a!important;}
</style>
"""
def brand(st, employee=False):
    st.markdown(CSS,unsafe_allow_html=True)
    st.markdown('<div class="pd-brand">Paie<span>Dyali</span></div><div class="pd-kicker">'+('Espace salariés' if employee else 'Espace entreprises')+'</div>',unsafe_allow_html=True)
    st.markdown("[Espace entreprises](?espace=entreprise) · [Site PaieDyali](https://paiedyali.fr/)" if employee else "[Centre d’aide](?espace=entreprise&aide=1) · [Site PaieDyali](https://paiedyali.fr/)")

def auth_hero(st):
    rows = [
        ("URSSAF",790,"#117a75"),("Retraite",420,"#537f9a"),
        ("Mutuelle",80,"#77b6a8"),("Prévoyance",45,"#aac6d1"),
        ("Autres",15,"#b9cbd0"),
    ]
    breakdown = "".join(
        '<div style="margin:.65rem 0"><div style="display:flex;justify-content:space-between;gap:10px;font-size:.88rem"><span>'+name+'</span><b>'+str(amount)+',00 €</b></div>'
        '<div style="height:7px;background:#edf1f3;border-radius:8px;margin-top:5px"><div style="height:7px;border-radius:8px;background:'+color+';width:'+str(round(amount/1350*100,2))+'%"></div></div></div>'
        for name,amount,color in rows
    )
    st.markdown(
        '<section class="pd-hero"><div style="font-size:.7rem;letter-spacing:.15em;color:#a9d2ce">LA PAIE SOUS UN NOUVEL ANGLE</div>'
        '<h2>Chaque salarié.<br>Chaque organisme.<br>Chaque euro.</h2>'
        '<p>Découvrez le coût de chaque salarié et la répartition de ses cotisations sociales par organisme, directement à partir de vos bulletins PDF.</p>'
        '<div class="pd-demo"><div style="display:flex;justify-content:space-between;gap:8px"><b>Salarié 001</b><small>Exemple fictif</small></div>'
        '<small>Coût total employeur</small><strong>3 350,00 €</strong>'
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0;padding:10px 0;border-bottom:1px solid #dce6e9">'
        '<div><small>Salaire brut</small><br><b>2 500,00 €</b></div><div><small>Cotisations patronales</small><br><b>850,00 €</b></div></div>'
        '<b>Cotisations par organisme</b>'+breakdown+
        '<div style="display:flex;justify-content:space-between;gap:8px;border-top:1px solid #dce6e9;padding-top:10px"><b>Total des cotisations</b><b style="color:#117a75">1 350,00 €</b></div>'
        '<small>Parts salariales et patronales · Données fictives</small></div>'
        '<p>✓ Un détail précis pour chaque salarié<br>✓ Une synthèse globale pour votre entreprise<br>✓ Vos bulletins ne sont pas archivés.</p></section>',
        unsafe_allow_html=True,
    )

ARTICLES = (
("Mon compte","Je ne parviens pas à me connecter","Vérifiez votre adresse e-mail et votre mot de passe. Confirmez votre adresse via le lien reçu. Si nécessaire, utilisez Mot de passe oublié. Après plusieurs tentatives, patientez avant de réessayer."),
("Mon compte","Je n’ai pas reçu le lien de confirmation","Vérifiez les courriers indésirables et l’adresse utilisée. Demandez un nouveau lien depuis la page de connexion. Seul le dernier lien non expiré est à utiliser ; sa validité est d’une heure."),
("Mon compte","J’ai oublié mon mot de passe","Choisissez Mot de passe oublié, renseignez votre adresse, puis utilisez le lien reçu pour définir un mot de passe de 12 caractères minimum."),
("Mon abonnement","Quels sont les tarifs ?","Les formules mensuelles HT sont 25 €, 35 €, 49 €, 79 € et 119 € selon l’effectif total. L’offre de lancement, sous réserve de disponibilité, est de 19 €, 26 €, 37 €, 59 € et 89 € pendant six mois. Un abonnement par SIREN."),
("Mon abonnement","Paiement, facture et résiliation","Depuis Gérer mon abonnement, accédez au portail de facturation pour retrouver vos factures, modifier votre moyen de paiement ou arrêter le renouvellement. Un paiement en attente ne débloque pas les analyses."),
("Mon entreprise","Mon SIRET change ou j’ai plusieurs établissements","Votre abonnement est rattaché au SIREN à neuf chiffres. Les SIRET de tous vos établissements doivent commencer par ce même SIREN. La tranche couvre l’effectif total de votre entreprise."),
("Mes bulletins","Quels fichiers importer ?","Importez un PDF original Quadra, lisible, de 15 Mo maximum et 70 pages maximum, pour un seul mois et un seul SIREN. Plusieurs établissements peuvent figurer dans le même PDF. Silae n’est pas encore proposé dans cette version."),
("Mes bulletins","Pourquoi mon fichier est-il refusé ?","Vérifiez le format original Quadra, le SIREN, la période, la taille du PDF et l’effectif souscrit. Une page illisible ou incomplète peut empêcher l’analyse."),
("Mes analyses","Comprendre les résultats et télécharger les rapports","La synthèse distingue coût employeur, cotisations et prélèvement à la source. Les ventilations estimatives sont signalées. Les résultats ne remplacent pas les états officiels. Les exports sont disponibles lorsque les contrôles de rapprochement le permettent."),
("Confidentialité","Que deviennent mes bulletins ?","Les PDF sont traités temporairement en mémoire. Aucun historique durable des bulletins ou des rapports n’est constitué. Téléchargez vos résultats puis utilisez Terminer l’analyse et effacer les données. Ne transmettez pas de bulletins ou de mots de passe au support par e-mail."),
)
def normalize(value):
    return ''.join(c for c in unicodedata.normalize("NFKD",value.casefold()) if not unicodedata.combining(c))
def search_articles(query):
    words=normalize(query).split()
    return [a for a in ARTICLES if all(w in normalize(" ".join(a)) for w in words)]
def help_page(st):
    brand(st)
    st.title("Comment pouvons-nous vous aider ?")
    st.caption("Centre d’aide PaieDyali · accessible sans compte")
    st.markdown("[Retour à l’espace client](?espace=entreprise)")
    query=st.text_input("Rechercher une réponse",placeholder="Connexion, paiement, SIREN, PDF…")
    matches=search_articles(query)
    if not matches:
        st.info("Aucun résultat. Essayez un autre mot ou contactez notre assistance.")
    for category in dict.fromkeys(a[0] for a in matches):
        st.subheader(category)
        for _,title,body in [a for a in matches if a[0]==category]:
            with st.expander(title):
                st.write(body)
    st.divider()
    st.subheader("Besoin d’aide ?")
    st.markdown("[Contacter l’assistance](mailto:contact@paiedyali.fr)")
    st.caption("Ne joignez aucun bulletin de paie ni identifiant confidentiel à votre message.")
