"""Pilot subscription gate. Separate Stripe test credentials; no public sign-up yet."""
import logging
import hashlib
import hmac
import json
import os
import re
import time
import stripe
import streamlit as st
from entreprise_catalogue import PLANS, PORTAL_CONFIGURATION, render_offer
from entreprise_identity import connect, identity_ui
from entreprise_schema import install_schema, purge_expired_security_records
from entreprise_billing import billing_ui, require_key, tax_options
from entreprise_catalogue import billing_catalogue

def password_ok(password, encoded):
    try:
        salt, digest = encoded.split(":")
        candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt),
                                   n=16384, r=8, p=1, dklen=32).hex()
        return hmac.compare_digest(candidate, digest)
    except (ValueError, TypeError):
        return False

def valid_subscription(subscription, customer_id, siren, price_id):
    if subscription.get("customer") != customer_id or subscription.get("status") != "active":
        return False
    if subscription.get("metadata", {}).get("siren") != siren:
        return False
    items = subscription.get("items", {}).get("data", [])
    return len(items) == 1 and items[0].get("quantity") == 1 and items[0].get("price", {}).get("id") == price_id

def require_subscription():
    live = os.getenv("ENTREPRISE_LIVE_ENABLED") == "1"
    secret = os.getenv("ENTREPRISE_STRIPE_LIVE_KEY" if live else "ENTREPRISE_STRIPE_TEST_KEY", "")
    base = os.getenv("ENTREPRISE_BASE_URL", "").rstrip("/")
    try:
        accounts = json.loads(os.getenv("ENTREPRISE_PILOT_ACCOUNTS", "{}"))
        if not isinstance(accounts, dict):
            raise ValueError()
    except (ValueError, TypeError):
        accounts = {}
    try:
        require_key(secret,live)
        if live:
            if os.getenv("ENTREPRISE_COMMERCIAL_READY")!="1" or os.getenv("ENTREPRISE_SELF_SERVICE")!="1":
                raise ValueError("Commercial gate closed")
            billing_catalogue(True)
            tax_options(secret,True)
        if not base.startswith("https://"):
            raise ValueError("Invalid base URL")
    except Exception:
        render_offer(st)
        st.stop()
    if os.getenv("ENTREPRISE_SELF_SERVICE") == "1":
        if not all(os.getenv(k) for k in ("ENTREPRISE_DATABASE_URL","SMTP_HOST","SMTP_PORT","SMTP_USER","SMTP_PASSWORD","SMTP_FROM")):
            render_offer(st)
            st.warning("Configuration du pilote incomplète.")
            st.stop()
        try:
            with connect() as connection:
                install_schema(connection)
                if not st.session_state.get('entreprise_security_purge_done'):
                    purge_expired_security_records(connection)
                    st.session_state['entreprise_security_purge_done']=True
            if not st.session_state.get("entreprise_identity"):
                render_offer(st)
            row = identity_ui(st,base,password_ok)
            if st.button("Se déconnecter",key="identity_logout"):
                st.session_state.pop("entreprise_identity",None)
                st.rerun()
            st.success("Adresse e-mail confirmée.")
            st.caption("SIREN : "+row["siren"])
            if live or os.getenv("ENTREPRISE_TEST_BILLING") == "1":
                return billing_ui(st,secret,base,row,live=live)
            st.info("Inscription pilote validée. Le paiement autonome sera activé après validation du compteur de lancement.")
        except Exception as exc:
            logging.getLogger("entreprise.subscription").warning("Pilot failure type=%s",type(exc).__name__)
            st.error("Service d'inscription momentanément indisponible.")
        st.stop()
    if not accounts:
        render_offer(st)
        st.stop()
    email = st.session_state.get("entreprise_login")
    if email not in accounts:
        render_offer(st)
        with st.form("entreprise_login_form"):
            entered = st.text_input("Adresse e-mail").strip().lower()
            password = st.text_input("Mot de passe", type="password")
            submit = st.form_submit_button("Se connecter")
        if submit:
            now = time.monotonic()
            if now < st.session_state.get("entreprise_next_attempt", 0):
                st.error("Réessayez dans quelques secondes.")
                st.stop()
            st.session_state["entreprise_next_attempt"] = now + 3
            account = accounts.get(entered, {})
            if password_ok(password, account.get("password_hash", "")):
                st.session_state["entreprise_login"] = entered
                st.rerun()
            st.error("Identifiants incorrects.")
        st.stop()
    account = accounts[email]
    if st.button("Se déconnecter", key="entreprise_logout"):
        st.session_state.pop("entreprise_login", None)
        st.rerun()
    siren = account.get("siren", "")
    customer = account.get("customer_id", "")
    price = account.get("price_id", "")
    limit = account.get("max_employees")
    if not re.fullmatch(r"\d{9}", siren) or not customer.startswith("cus_") or not price.startswith("price_") or type(limit) is not int or limit < 1:
        st.error("Compte pilote non configuré.")
        st.stop()
    st.caption(f"SIREN abonné : {siren} · Jusqu'à {limit} salariés")
    try:
        price_obj = stripe.Price.retrieve(price, api_key=secret)
        if (not price_obj.active or price_obj.livemode or price_obj.currency != "eur"
                or price_obj.type != "recurring" or price_obj.recurring.interval != "month"
                or price_obj.recurring.interval_count != 1):
            st.error("Tarif mensuel de test non configuré.")
            st.stop()
        subscriptions = list(stripe.Subscription.list(customer=customer, status="all", limit=100, api_key=secret).auto_paging_iter())
        active = any(valid_subscription(s, customer, siren, price) for s in subscriptions)
        if not active:
            st.info("Un abonnement actif est nécessaire avant toute analyse.")
            if any(s.status in ("active", "trialing", "past_due", "unpaid", "incomplete", "paused") for s in subscriptions):
                st.warning("Un abonnement existe déjà. Contactez le support pour régulariser votre accès.")
                st.stop()
            if st.button("Souscrire (mode test)", type="primary"):
                checkout = stripe.checkout.Session.create(
                    customer=customer, mode="subscription", api_key=secret,
                    line_items=[{"price":price,"quantity":1}],
                    subscription_data={"metadata":{"siren":siren}},
                    automatic_tax={"enabled":True},
                    billing_address_collection="required",
                    customer_update={"address":"auto","name":"auto"},
                    tax_id_collection={"enabled":True},
                    payment_method_types=["card"],
                    success_url=base+"/?espace=entreprise",
                    cancel_url=base+"/?espace=entreprise",
                    idempotency_key="entreprise-"+customer+"-"+price+"-"+str(int(time.time()//1800)))
                st.link_button("Continuer vers Stripe", checkout.url)
            st.stop()
        if st.button("Gérer mon abonnement"):
            portal = stripe.billing_portal.Session.create(customer=customer,api_key=secret,configuration=PORTAL_CONFIGURATION,return_url=base+"/?espace=entreprise")
            st.link_button("Ouvrir le portail Stripe", portal.url)
        return siren, limit
    except stripe.StripeError:
        st.error("Vérification de l’abonnement indisponible. Aucun accès accordé.")
        st.stop()
