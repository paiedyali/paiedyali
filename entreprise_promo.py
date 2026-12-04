"""Durable promotional checkout reservations. Separate test and live schemas.
Never release a slot based solely on elapsed time; Stripe must confirm expiry.
"""
import uuid
from entreprise_catalogue import PROMO_LIMIT

LOCK_ID = 72619401

def reserve_checkout(c, siret, customer_id, price_id, limit=PROMO_LIMIT):
    # All reservations share one transaction lock across all price tiers.
    c.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
    existing = c.execute("SELECT * FROM entreprise_checkout_attempts WHERE siret=%s AND state IN ('pending','open') FOR UPDATE", (siret,)).fetchone()
    if existing:
        if existing["customer_id"] != customer_id or existing["price_id"] != price_id:
            raise ValueError("Checkout mismatch")
        return existing
    slot = c.execute("SELECT state FROM entreprise_promo_slots WHERE siret=%s", (siret,)).fetchone()
    count = c.execute("SELECT count(*) AS n FROM entreprise_promo_slots").fetchone()["n"]
    promo = slot is None and count < limit
    attempt = uuid.uuid4()
    if promo:
        c.execute("INSERT INTO entreprise_promo_slots(siret,state) VALUES (%s,'reserved')", (siret,))
    return c.execute("""INSERT INTO entreprise_checkout_attempts
        (id,siret,customer_id,price_id,promo,state) VALUES (%s,%s,%s,%s,%s,'pending') RETURNING *""",
        (attempt,siret,customer_id,price_id,promo)).fetchone()

def record_checkout(c, attempt_id, checkout_id):
    c.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
    row = c.execute("""UPDATE entreprise_checkout_attempts SET checkout_id=%s,state='open'
        WHERE id=%s AND state IN ('pending','open') AND (checkout_id IS NULL OR checkout_id=%s) RETURNING *""",
        (checkout_id,attempt_id,checkout_id)).fetchone()
    if not row:
        raise ValueError("Checkout no longer pending")
    if row["promo"]:
        c.execute("UPDATE entreprise_promo_slots SET checkout_id=%s WHERE siret=%s AND state='reserved'", (checkout_id,row["siret"]))
    return row

def checkout_transition(session,live=False,subscription=None):
    if session.get("livemode") is not live or session.get("mode") != "subscription":
        return None
    if session.get("status") == "complete" and session.get("payment_status") == "paid" and session.get("subscription"):
        return "paid"
    if session.get("status") == "expired" and session.get("payment_status") == "unpaid" and not session.get("subscription"):
        return "expired"
    # A completed asynchronous checkout may remain unpaid indefinitely.
    # Release only after Stripe confirms the initial subscription expired
    # without payment; never release on a transient SEPA failure.
    if (session.get("status")=="complete" and session.get("payment_status")=="unpaid"
        and subscription and subscription.get("id")==session.get("subscription")
        and subscription.get("customer")==session.get("customer")
        and subscription.get("livemode") is live
        and subscription.get("status")=="incomplete_expired"):
        invoice=subscription.get("latest_invoice") or {}
        if isinstance(invoice,dict) and invoice.get("status")=="void" and invoice.get("amount_paid")==0:
            return "expired"
    return None

def reconcile_checkout(c, attempt_id, session,live=False,subscription=None):
    state = checkout_transition(session,live=live,subscription=subscription)
    if not state:
        return False
    c.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
    row = c.execute("SELECT * FROM entreprise_checkout_attempts WHERE id=%s FOR UPDATE", (attempt_id,)).fetchone()
    if not row or row["state"] != "open":
        return False
    meta = session.get("metadata", {})
    if (session.get("id") != row["checkout_id"] or session.get("customer") != row["customer_id"]
        or meta.get("siret") != row["siret"] or meta.get("attempt_id") != str(row["id"])
        or meta.get("price_id") != row["price_id"]):
        return False
    c.execute("UPDATE entreprise_checkout_attempts SET state=%s WHERE id=%s", (state,attempt_id))
    if row["promo"]:
        if state == "paid":
            c.execute("UPDATE entreprise_promo_slots SET state='redeemed' WHERE siret=%s AND checkout_id=%s AND state='reserved'", (row["siret"],row["checkout_id"]))
        else:
            c.execute("DELETE FROM entreprise_promo_slots WHERE siret=%s AND checkout_id=%s AND state='reserved'", (row["siret"],row["checkout_id"]))
    return True
