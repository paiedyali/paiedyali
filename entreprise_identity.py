"""Self-service identity for the isolated test environment."""
import hashlib
import logging
import os
import re
import secrets
import smtplib
import ssl
import uuid
from email.message import EmailMessage
from urllib.parse import urlencode
import psycopg
from psycopg.rows import dict_row
from entreprise_schema import install_schema
from entreprise_catalogue import PLANS

logger = logging.getLogger("entreprise.identity")
TERMS_VERSION = "pilote-siren-2026-12"
LIVE_TERMS_VERSION = "commercial-siren-2026-12"
EMAIL_RE = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")

def connect():
    live=os.getenv("ENTREPRISE_LIVE_ENABLED")=="1"
    # A separate schema on the same database keeps pilot accounts and slots isolated.
    return psycopg.connect(os.environ["ENTREPRISE_DATABASE_URL"], row_factory=dict_row, connect_timeout=5,
                           options="-c search_path=entreprise_siren_live" if live else "-c search_path=entreprise_siren_test")

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

def password_hash(password):
    if not 12 <= len(password) <= 128:
        raise ValueError("Mot de passe : 12 à 128 caractères.")
    salt = secrets.token_bytes(16)
    return salt.hex()+":"+hashlib.scrypt(password.encode(),salt=salt,n=16384,r=8,p=1,dklen=32).hex()

def valid_siren(s):
    if not re.fullmatch(r"[0-9]{9}",s) or s == "0"*9:
        return False
    return sum(sum(map(int,str(int(x)*(2 if i%2==1 else 1)))) for i,x in enumerate(s))%10==0

def rate_limit(c,bucket,maximum,seconds):
    row=c.execute("""INSERT INTO entreprise_auth_limits(bucket,attempts,expires_at)
        VALUES (%s,1,now()+%s*interval '1 second')
        ON CONFLICT(bucket) DO UPDATE SET
        attempts=CASE WHEN entreprise_auth_limits.expires_at<=now() THEN 1 ELSE entreprise_auth_limits.attempts+1 END,
        expires_at=CASE WHEN entreprise_auth_limits.expires_at<=now() THEN excluded.expires_at ELSE entreprise_auth_limits.expires_at END
        RETURNING attempts""",(digest(bucket),seconds)).fetchone()
    return row["attempts"]<=maximum

def issue_token(c,account_id,purpose):
    token=secrets.token_urlsafe(32)
    c.execute("UPDATE entreprise_email_tokens SET used_at=now() WHERE account_id=%s AND purpose=%s AND used_at IS NULL",(account_id,purpose))
    c.execute("INSERT INTO entreprise_email_tokens(token_digest,account_id,purpose,expires_at) VALUES (%s,%s,%s,now()+interval '1 hour')",(digest(token),account_id,purpose))
    return token

def send_token(email,token,purpose,base):
    subject="Confirmez votre adresse e-mail" if purpose=="verify" else "Réinitialisez votre mot de passe"
    url=base+"/?"+urlencode({"espace":"entreprise",purpose:token})
    msg=EmailMessage()
    msg["From"]="PaieDyali <"+os.environ["SMTP_FROM"]+">"
    msg["To"]=email
    msg["Reply-To"]="contact@paiedyali.fr"
    msg["Subject"]="PaieDyali — "+subject
    msg.set_content("Bonjour,\n\n"+subject+" :\n"+url+"\n\nCe lien est valable une heure et utilisable une seule fois. Si vous n'êtes pas à l'origine de cette demande, ignorez ce message.\n\nPaieDyali")
    with smtplib.SMTP_SSL(os.environ["SMTP_HOST"],int(os.environ["SMTP_PORT"]),timeout=15,context=ssl.create_default_context()) as smtp:
        smtp.login(os.environ["SMTP_USER"],os.environ["SMTP_PASSWORD"])
        refused = smtp.send_message(msg)
        if refused:
            raise smtplib.SMTPRecipientsRefused(refused)
    logger.warning("Entreprise SMTP: message accepted by relay; purpose=%s", purpose)

def register(email,siren,company,password,maximum):
    if not EMAIL_RE.fullmatch(email) or len(email)>254 or not valid_siren(siren) or not 2<=len(company)<=200 or maximum not in [p.maximum for p in PLANS]:
        raise ValueError("Vérifiez les informations saisies.")
    hashed=password_hash(password)
    with connect() as c:
        if not rate_limit(c,"registration",30,3600):
            logger.warning("Entreprise registration: rate limited")
            return None
        row=c.execute("""INSERT INTO entreprise_accounts(id,email,siren,company_name,password_hash,plan_max,terms_version)
            VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING id""",
            (uuid.uuid4(),email,siren,company,hashed,maximum,LIVE_TERMS_VERSION if os.getenv("ENTREPRISE_LIVE_ENABLED")=="1" else TERMS_VERSION)).fetchone()
        if row:
            logger.warning("Entreprise registration: account created")
            return issue_token(c,row["id"],"verify")
        logger.warning("Entreprise registration: existing email or establishment")
        if c.execute("SELECT 1 FROM entreprise_accounts WHERE email=%s",(email,)).fetchone():
            raise ValueError("Cette adresse e-mail est déjà utilisée. Connectez-vous à votre compte ou utilisez une autre adresse e-mail.")
        if c.execute("SELECT 1 FROM entreprise_accounts WHERE siren=%s",(siren,)).fetchone():
            raise ValueError("Ce SIREN est déjà enregistré. Connectez-vous à votre espace entreprise ou contactez le support.")
        return None

def resend(email,purpose):
    with connect() as c:
        if not rate_limit(c,"mail-global",30,3600) or not rate_limit(c,"mail:"+email,3,3600):
            return None
        row=c.execute("SELECT id,verified_at FROM entreprise_accounts WHERE email=%s FOR UPDATE",(email,)).fetchone()
        if row and ((purpose=="verify" and not row["verified_at"]) or (purpose=="reset" and row["verified_at"])):
            return issue_token(c,row["id"],purpose)
        logger.warning("Entreprise resend: ineligible; purpose=%s",purpose)

def consume(token,purpose,new_password=None):
    if len(token)>100:
        return False
    hashed=password_hash(new_password) if purpose=="reset" else None
    with connect() as c:
        row=c.execute("""UPDATE entreprise_email_tokens SET used_at=now()
            WHERE token_digest=%s AND purpose=%s AND used_at IS NULL AND expires_at>now()
            RETURNING account_id""",(digest(token),purpose)).fetchone()
        if not row:
            if purpose=="verify":
                prior=c.execute("""SELECT a.verified_at FROM entreprise_email_tokens t JOIN entreprise_accounts a ON a.id=t.account_id WHERE t.token_digest=%s AND t.purpose=\'verify\' AND t.used_at IS NOT NULL AND t.expires_at>now()""",(digest(token),)).fetchone()
                if prior and prior["verified_at"]:
                    return True
            logger.warning("Entreprise token: invalid or expired; purpose=%s",purpose)
            return False
        if purpose=="verify":
            c.execute("UPDATE entreprise_accounts SET verified_at=now() WHERE id=%s",(row["account_id"],))
        else:
            c.execute("UPDATE entreprise_accounts SET password_hash=%s WHERE id=%s",(hashed,row["account_id"]))
        logger.warning("Entreprise token: consumed; purpose=%s",purpose)
        return True

def login(email,password,password_ok):
    if len(email)>254 or len(password)>128:
        return None
    with connect() as c:
        if not rate_limit(c,"login-global",150,900) or not rate_limit(c,"login:"+email,8,900):
            logger.warning("Entreprise login: rate limited")
            return None
        account=c.execute("SELECT * FROM entreprise_accounts WHERE email=%s",(email,)).fetchone()
        dummy="00"*16+":"+"00"*32
        valid=password_ok(password,account["password_hash"] if account else dummy)
        if valid and account and account["verified_at"]:
            logger.warning("Entreprise login: success")
            return account
        logger.warning("Entreprise login: %s", "account absent" if not account else "password mismatch" if not valid else "email not verified")

def identity_ui(st,base,password_ok):
    for purpose in ("verify","reset"):
        token=st.query_params.get(purpose)
        if token:
            new=None
            if purpose=="reset":
                new=st.text_input("Nouveau mot de passe",type="password")
            if st.button("Confirmer" if purpose=="verify" else "Modifier le mot de passe"):
                try:
                    ok=consume(token,purpose,new)
                except ValueError as exc:
                    st.error(str(exc))
                    st.stop()
                del st.query_params[purpose]
                st.session_state["identity_notice"]=("Adresse e-mail confirmée. Connectez-vous." if purpose=="verify" else "Mot de passe modifié. Connectez-vous avec le nouveau mot de passe.") if ok else "Lien invalide ou expiré. Demandez un nouveau lien si nécessaire."
                st.session_state.pop("entreprise_identity",None)
                st.session_state.pop("pd_registration_complete",None)
                st.session_state["pd_auth_mode"] = "Connexion"
                st.rerun()
            st.stop()
    notice=st.session_state.pop("identity_notice",None)
    if notice: st.info(notice)
    identity=st.session_state.get("entreprise_identity")
    if identity:
        with connect() as c:
            row=c.execute("SELECT * FROM entreprise_accounts WHERE id=%s",(identity["id"],)).fetchone()
        if row and row["verified_at"] and secrets.compare_digest(row["password_hash"],identity["hash"]):
            return row
        st.session_state.pop("entreprise_identity",None)
    if st.session_state.get("pd_registration_complete"):
        st.success("**Confirmez votre adresse e-mail**\n\nUn lien de confirmation vous a été envoyé. Consultez votre boîte de réception et, si nécessaire, vos courriers indésirables.")
        if st.button("Retour à la connexion", key="pd_registration_back", type="primary"):
            st.session_state.pop("pd_registration_complete", None)
            st.session_state["pd_auth_mode"] = "Connexion"
            st.rerun()
        st.stop()
    live=os.getenv("ENTREPRISE_LIVE_ENABLED")=="1"
    from entreprise_design import auth_hero
    left,right=st.columns([1,1],gap="large")
    with right:
        auth_hero(st)
    with left:
        mode=st.radio("Espace client",["Connexion","Créer un compte","Mot de passe oublié"],horizontal=True,label_visibility="collapsed",key="pd_auth_mode")
        if mode=="Connexion":
            st.subheader("Heureux de vous retrouver.")
            st.caption("Accédez à votre espace de gestion.")
            with st.form("identity-login"):
                email=st.text_input("E-mail").strip().lower()
                pw=st.text_input("Mot de passe",type="password",key="entreprise_login_password")
                submitted=st.form_submit_button("Se connecter",use_container_width=True)
            if submitted:
                account=login(email,pw,password_ok)
                if account:
                    st.session_state["entreprise_identity"]={"id":str(account["id"]),"hash":account["password_hash"]}
                    st.rerun()
                st.error("Connexion impossible. Vérifiez vos identifiants et la validation de votre adresse.")
        elif mode=="Créer un compte":
            st.subheader("Créez votre espace entreprise.")
            st.caption("Un abonnement par SIREN, tous établissements confondus.")
            with st.form("identity-register"):
                email=st.text_input("E-mail professionnel").strip().lower()
                siren=st.text_input("SIREN (9 chiffres)").replace(" ","")
                st.caption("Tous les bulletins doivent appartenir à ce SIREN. Plusieurs établissements sont acceptés dans la limite de l’effectif total souscrit.")
                company=st.text_input("Raison sociale").strip()
                plan=st.selectbox("Effectif total de l’entreprise",PLANS,format_func=lambda p:p.label+" salariés")
                pw=st.text_input("Mot de passe (12 caractères minimum)",type="password",key="entreprise_registration_password")
                if live:
                    st.markdown("[CGV](https://paiedyali.fr/cgv-entreprises.html) · [Confidentialité](https://paiedyali.fr/confidentialite-entreprises.html) · [Accord de sous-traitance RGPD](https://paiedyali.fr/accord-sous-traitance.html)")
                accepted=st.checkbox("J'accepte les CGV et l’accord de sous-traitance RGPD et confirme avoir pris connaissance de la politique de confidentialité." if live else "J'accepte de participer au test technique, sans paiement réel ni données de paie réelles.")
                submitted=st.form_submit_button("Créer mon compte" if live else "Créer mon compte test",use_container_width=True)
            if submitted:
                if not accepted: st.error("Veuillez accepter les documents contractuels." if live else "Confirmez votre participation au pilote.")
                else:
                    try:
                        token=register(email,siren,company,pw,plan.maximum)
                        if token:
                            send_token(email,token,"verify",base)
                            st.session_state["pd_registration_complete"] = True
                            st.rerun()
                        else:
                            st.warning("Inscription momentanément indisponible. Réessayez plus tard.")
                    except ValueError as exc: st.error(str(exc))
                    except (OSError,smtplib.SMTPException) as exc:
                        logger.warning("Entreprise SMTP: registration send failed; type=%s",type(exc).__name__)
                        st.error("Envoi indisponible. Utilisez le renvoi du lien plus tard.")
        else:
            st.subheader("Retrouvez votre accès.")
            with st.form("identity-resend"):
                email=st.text_input("Adresse e-mail").strip().lower()
                purpose=st.radio("Demande",["verify","reset"],format_func=lambda v:"Renvoyer le lien de confirmation" if v=="verify" else "Réinitialiser le mot de passe")
                submitted=st.form_submit_button("Envoyer",use_container_width=True)
            if submitted:
                if EMAIL_RE.fullmatch(email) and len(email)<=254:
                    token=resend(email,purpose)
                    if token:
                        try: send_token(email,token,purpose,base)
                        except (OSError,smtplib.SMTPException) as exc:
                            logger.warning("Entreprise SMTP: resend failed; type=%s",type(exc).__name__)
                            st.error("Envoi momentanément indisponible.")
                            st.stop()
                st.info("Si le compte est éligible, un e-mail sera envoyé.")
    st.stop()
