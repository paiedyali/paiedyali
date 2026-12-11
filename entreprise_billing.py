"""Self-service billing; explicit isolated live configuration required."""
import logging
import json
from urllib.parse import urlsplit
import streamlit.components.v1 as components
import os
import time
import stripe
from entreprise_catalogue import PLANS, PORTAL_CONFIGURATION, PROMO_LIMIT, PROMO_MONTHS, billing_catalogue
from entreprise_identity import connect
from entreprise_promo import reserve_checkout, record_checkout, reconcile_checkout

log = logging.getLogger("entreprise.billing")
BLOCKING = {"active","trialing","past_due","unpaid","incomplete","paused"}

def test_key(secret):
    if not secret.startswith("sk_test_"):
        raise ValueError("Test key required")

def require_key(secret,live=False):
    if live:
        if os.getenv("ENTREPRISE_LIVE_ENABLED")!="1" or not secret.startswith(("sk_live_","rk_live_")):
            raise ValueError("Live billing disabled")
    else:
        test_key(secret)

def tax_options(secret,live=False):
    if not live:
        return {"line_item":{}}
    rate=stripe.TaxRate.retrieve(os.environ.get("ENTREPRISE_LIVE_TAX_RATE","txr_1UitkpLpGYqpYb7go6spSxPS"),api_key=secret)
    if not (rate.get("livemode") is True and rate.get("active") is True
            and rate.get("percentage")==20 and rate.get("inclusive") is False
            and rate.get("country")=="FR"):
        raise ValueError("Invalid French VAT rate")
    return {"line_item":{"tax_rates":[rate["id"]]}}

def paid_access(s, customer, siren, price, now=None, live=False):
    now = time.time() if now is None else now
    items = s.get("items",{}).get("data",[])
    invoice = s.get("latest_invoice") or {}
    if live and (not isinstance(invoice,dict) or invoice.get("livemode") is not True or (invoice.get("customer_address") or {}).get("country")!="FR"):
        return False
    return (s.get("livemode") is live and s.get("status") == "active"
        and s.get("customer") == customer and s.get("metadata",{}).get("siren") == siren
        and len(items)==1 and items[0].get("quantity")==1
        and items[0].get("price",{}).get("id")==price
        and (s.get("current_period_end") or 0)>now
        and not s.get("pause_collection")
        and isinstance(invoice,dict) and invoice.get("status")=="paid"
        and invoice.get("paid") is True and invoice.get("amount_paid",0)>0
        and invoice.get("customer")==customer and invoice.get("subscription")==s.get("id"))

def check_price(secret,plan,live=False):
    p=stripe.Price.retrieve(plan.price,api_key=secret)
    recurring=p.get("recurring") or {}
    if not (p.get("livemode") is live and p.get("active") and p.get("currency")=="eur"
            and p.get("unit_amount")==plan.normal*100 and p.get("tax_behavior")=="exclusive"
            and recurring.get("interval")=="month" and recurring.get("interval_count")==1):
        raise ValueError("Invalid price")
    return p

def check_coupon(secret,plan,product,live=False):
    c=stripe.Coupon.retrieve(plan.coupon,api_key=secret,expand=["applies_to"])
    if not (c.get("livemode") is live and c.get("valid") and c.get("currency")=="eur"
            and c.get("amount_off")==(plan.normal-plan.launch)*100
            and c.get("duration")=="repeating" and c.get("duration_in_months")==6):
        raise ValueError("Invalid launch coupon")
    products=(c.get("applies_to") or {}).get("products") or []
    if (live or products) and product not in products:
        raise ValueError("Coupon product mismatch")

def customer_for(secret,row,live=False):
    # Lock account through customer creation. A stable idempotency key prevents
    # duplicates on retry; never recreate an already linked customer.
    with connect() as c:
        a=c.execute("SELECT * FROM entreprise_accounts WHERE id=%s FOR UPDATE",(row["id"],)).fetchone()
        if not a or not a["verified_at"]:
            raise ValueError("Unverified account")
        if a["customer_id"]:
            return a["customer_id"]
        obj=stripe.Customer.create(api_key=secret,email=a["email"],name=a["company_name"],
            metadata={"siren":a["siren"],"account_id":str(a["id"])},
            idempotency_key="pd-ent-customer-"+("live-" if live else "")+str(a["id"]))
        if obj.get("livemode") is not live:
            raise ValueError("Unexpected customer mode")
        c.execute("UPDATE entreprise_accounts SET customer_id=%s WHERE id=%s",(obj.id,a["id"]))
        return obj.id

def subscriptions(secret,customer):
    return list(stripe.Subscription.list(api_key=secret,customer=customer,status="all",
        limit=100,expand=["data.latest_invoice"]).auto_paging_iter())

def refresh_open(secret,siren=None,live=False):
    # Reconcile other users' expired slots too, without exposing their data.
    with connect() as c:
        if siren:
            rows=c.execute("SELECT * FROM entreprise_checkout_attempts WHERE state='open' AND siren=%s",(siren,)).fetchall()
        else:
            rows=c.execute("SELECT * FROM entreprise_checkout_attempts WHERE state='open' AND promo AND created_at<now()-interval '30 minutes' ORDER BY created_at LIMIT 100").fetchall()
    for a in rows:
        session=stripe.checkout.Session.retrieve(a["checkout_id"],api_key=secret)
        sub=None
        if session.get("status")=="complete" and session.get("payment_status")=="unpaid" and session.get("subscription"):
            sub=stripe.Subscription.retrieve(session["subscription"],api_key=secret,expand=["latest_invoice"])
        with connect() as c:
            reconcile_checkout(c,a["id"],session,live=live,subscription=sub)

def checkout_customer_options():
    # B2B identity is already recorded by SIREN; VAT ID is not mandatory.
    return {"billing_address_collection":"required","customer_update":{"address":"auto","name":"auto"},"tax_id_collection":{"enabled":False}}

def checkout_payment_methods(live=False):
    # Launch with recurring cards only. SEPA remains available in sandbox.
    return ["card","sepa_debit"] if not live and os.getenv("ENTREPRISE_TEST_SEPA")=="1" else ["card"]

def begin_checkout(secret,base,row,plan,customer,live=False):
    require_key(secret,live)
    p=check_price(secret,plan,live)
    tax=tax_options(secret,live)
    refresh_open(secret,row["siren"],live)
    refresh_open(secret,live=live)
    with connect() as c:
        # Serialize the subscription check with new reservations for this account.
        c.execute("SELECT id FROM entreprise_accounts WHERE id=%s FOR UPDATE",(row["id"],))
        if any(s.get("status") in BLOCKING for s in subscriptions(secret,customer)):
            raise ValueError("Existing subscription")
        attempt=reserve_checkout(c,row["siren"],customer,plan.price)
    if attempt["checkout_id"]:
        session=stripe.checkout.Session.retrieve(attempt["checkout_id"],api_key=secret)
        if session.get("status")=="open" and session.get("customer")==customer and session.get("livemode") is live:
            return session
        raise ValueError("Refresh checkout")
    # Stripe idempotency keys are retained at least 24 hours. An uncertain old
    # request is deliberately blocked rather than risking a second subscription.
    if time.time()-attempt["created_at"].timestamp()>20*3600:
        raise ValueError("Pending checkout requires support")
    metadata={"siren":row["siren"],"attempt_id":str(attempt["id"]),"price_id":plan.price}
    opts={}
    if attempt["promo"]:
        check_coupon(secret,plan,p.get("product"),live)
        opts["discounts"]=[{"coupon":plan.coupon}]
    session=stripe.checkout.Session.create(api_key=secret,customer=customer,mode="subscription",
        line_items=[{"price":plan.price,"quantity":1,**tax["line_item"]}],metadata=metadata,
        subscription_data={"metadata":metadata},
        automatic_tax={"enabled":not live},**checkout_customer_options(),
        payment_method_types=checkout_payment_methods(live),success_url=base+"/?espace=entreprise",
        cancel_url=base+"/?espace=entreprise",
        idempotency_key="pd-ent-checkout-"+str(attempt["id"]),**opts)
    if session.get("livemode") is not live or session.get("customer")!=customer:
        raise ValueError("Unexpected checkout")
    with connect() as c:
        record_checkout(c,attempt["id"],session.id)
    return session

def billing_ui(st,secret,base,row,live=False):
    require_key(secret,live)
    plans,portal_configuration=billing_catalogue(live)
    plan=next(p for p in plans if p.maximum==row["plan_max"])
    if not live:
        st.caption("Mode test Stripe — aucun débit réel.")
    st.write(f"Formule : {plan.label} salariés · {plan.normal} € HT/mois")
    stage="customer_for"
    try:
        customer=customer_for(secret,row,live)
        stage="refresh_open"
        refresh_open(secret,row["siren"],live)
        stage="subscriptions"
        subs=subscriptions(secret,customer)
    except Exception as exc:
        log.warning("Billing failure stage=%s type=%s sqlstate=%s http_status=%s",stage,type(exc).__name__,getattr(exc,"sqlstate",None),getattr(exc,"http_status",None))
        st.error("Service de facturation momentanément indisponible. Votre compte reste enregistré.")
        st.stop()
    active=any(paid_access(s,customer,row["siren"],plan.price,live=live) for s in subs)
    if any(s.get("status") in BLOCKING for s in subs):
        if st.button("Gérer mon abonnement" if live else "Gérer mon abonnement test"):
            portal=stripe.billing_portal.Session.create(api_key=secret,customer=customer,
                configuration=portal_configuration,return_url=base+"/?espace=entreprise")
            st.link_button("Ouvrir le portail Stripe",portal.url)
        if active:
            st.success("Abonnement actif." if live else "Abonnement test actif. Utilisez uniquement des bulletins anonymisés.")
            return row["siren"],plan.maximum
        st.warning("Abonnement non réglé ou en cours de validation. Accès aux analyses bloqué.")
        st.stop()
    # Display the offer using the same eligibility rules as reserve_checkout.
    # The final reservation remains atomic when the user starts Checkout.
    with connect() as c:
        attempt = c.execute("SELECT promo FROM entreprise_checkout_attempts WHERE siren=%s AND state IN ('pending','open')", (row["siren"],)).fetchone()
        slot = c.execute("SELECT state FROM entreprise_promo_slots WHERE siren=%s", (row["siren"],)).fetchone()
        count = c.execute("SELECT count(*) AS n FROM entreprise_promo_slots").fetchone()["n"]
    eligible = bool(attempt["promo"]) if attempt else slot is None and count < PROMO_LIMIT
    if eligible:
        st.markdown(f"**Offre de lancement réservée aux {PROMO_LIMIT} premiers abonnés**")
        st.markdown(f"### {plan.launch} € HT/mois · ~~{plan.normal} €~~")
        st.write(f"Tarif préférentiel pendant les {PROMO_MONTHS} premiers mois, puis {plan.normal} € HT/mois à partir du 7ᵉ mois.")
        st.caption("TVA en sus. Offre confirmée lors de la souscription.")
    else:
        st.markdown(f"### {plan.normal} € HT/mois")
        st.caption("TVA en sus.")
    if st.button("Souscrire et accéder au paiement" if live else "Souscrire en mode test",type="primary"):
        session=begin_checkout(secret,base,row,plan,customer,live)
        if session.get("status")=="open" and session.get("url"):
            checkout_url = session.url
            parsed = urlsplit(checkout_url)
            if parsed.scheme != "https" or parsed.hostname != "checkout.stripe.com" or parsed.username or parsed.password:
                raise ValueError("Unexpected checkout URL")
            st.caption("Redirection vers le paiement sécurisé Stripe…")
            components.html(
                "<script>try { window.top.location.assign(" +
                json.dumps(checkout_url).replace("<", "\\u003c") +
                "); } catch (e) { /* Browser sandbox: use the visible fallback. */ }</script>",
                height=0,
            )
            st.link_button("Ouvrir le paiement si la redirection ne démarre pas", checkout_url)
        else:
            st.info("Actualisez votre espace pour vérifier le paiement.")
    st.stop()
