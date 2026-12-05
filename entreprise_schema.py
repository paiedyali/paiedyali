"""Schema for the self-service pilot. Apply only to the dedicated Entreprise database.
No payroll documents or card details are stored here.
"""
import os

CREATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS entreprise_accounts (
    id UUID PRIMARY KEY,
    email TEXT NOT NULL UNIQUE CHECK(email = lower(email)),
    siren VARCHAR(9) NOT NULL UNIQUE CHECK(siren ~ '^[0-9]{9}$'),
    company_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    plan_max INTEGER NOT NULL CHECK(plan_max IN (10,25,50,100,250)),
    verified_at TIMESTAMPTZ,
    customer_id TEXT UNIQUE,
    terms_version TEXT NOT NULL,
    terms_accepted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS entreprise_email_tokens (
    token_digest CHAR(64) PRIMARY KEY,
    account_id UUID NOT NULL REFERENCES entreprise_accounts(id) ON DELETE CASCADE,
    purpose TEXT NOT NULL CHECK(purpose IN ('verify','reset')),
    expires_at TIMESTAMPTZ NOT NULL,
    used_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS entreprise_promo_slots (
    siren VARCHAR(9) PRIMARY KEY,
    checkout_id TEXT UNIQUE,
    state TEXT NOT NULL CHECK(state IN ('reserved','redeemed')),
    reserved_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS entreprise_checkout_attempts (
    id UUID PRIMARY KEY,
    siren VARCHAR(9) NOT NULL REFERENCES entreprise_accounts(siren),
    customer_id TEXT NOT NULL,
    price_id TEXT NOT NULL,
    promo BOOLEAN NOT NULL,
    checkout_id TEXT UNIQUE,
    state TEXT NOT NULL CHECK(state IN ('pending','open','paid','expired')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS entreprise_one_pending_checkout
ON entreprise_checkout_attempts(siren) WHERE state IN ('pending','open');
CREATE TABLE IF NOT EXISTS entreprise_stripe_events (
    event_id TEXT PRIMARY KEY,
    processed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS entreprise_auth_limits (
    bucket TEXT PRIMARY KEY,
    attempts INTEGER NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL
);
"""
def install_schema(connection):
    with connection.transaction():
        schema = "entreprise_siren_live" if os.getenv("ENTREPRISE_LIVE_ENABLED")=="1" else "entreprise_siren_test"
        connection.execute("CREATE SCHEMA IF NOT EXISTS "+schema)
        connection.execute("SET LOCAL search_path TO "+schema)
        connection.execute(CREATE_SCHEMA)


def purge_expired_security_records(connection):
    """Only expired transient records; never delete accounts or billing evidence."""
    with connection.transaction():
        connection.execute("DELETE FROM entreprise_email_tokens WHERE expires_at < now()-interval '7 days'")
        connection.execute("DELETE FROM entreprise_auth_limits WHERE expires_at < now()-interval '7 days'")
