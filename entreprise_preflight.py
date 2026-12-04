"""Read-only Stripe preflight. Run from Render shell; never prints credentials."""
import os
import sys
import stripe
from entreprise_catalogue import billing_catalogue
from entreprise_billing import check_price, check_coupon, tax_options

def main():
    secret=os.getenv("ENTREPRISE_STRIPE_LIVE_KEY","")
    if not secret.startswith(("rk_live_","sk_live_")):
        print("FAIL: production key missing or invalid prefix")
        return 1
    checks=[]
    def check(label, fn):
        try:
            fn()
            print("OK: "+label)
            checks.append(True)
        except Exception as exc:
            print("FAIL: "+label+" ("+type(exc).__name__+")")
            checks.append(False)
    plans,portal=billing_catalogue(True)
    for plan in plans:
        def verify(p=plan):
            price=check_price(secret,p,True)
            check_coupon(secret,p,price["product"],True)
        check("price and coupon "+str(plan.maximum),verify)
    check("French VAT 20% exclusive",lambda:tax_options(secret,True))
    def verify_portal():
        p=stripe.billing_portal.Configuration.retrieve(portal,api_key=secret)
        f=p["features"]
        if not (p["livemode"] and p["active"] and f["invoice_history"]["enabled"]
                and f["payment_method_update"]["enabled"] and f["subscription_cancel"]["enabled"]
                and f["subscription_cancel"]["mode"]=="at_period_end" and not f["subscription_update"]["enabled"]):
            raise ValueError("Portal configuration")
    check("customer portal configuration",verify_portal)
    check("customer read",lambda:stripe.Customer.list(api_key=secret,limit=1))
    check("subscription read",lambda:stripe.Subscription.list(api_key=secret,limit=1))
    check("invoice read",lambda:stripe.Invoice.list(api_key=secret,limit=1))
    print("Read-only preflight: "+("PASS" if all(checks) else "FAIL"))
    print("No customer, subscription, invoice or payment created. Write permissions not tested.")
    return 0 if all(checks) else 1

if __name__=="__main__":
    sys.exit(main())
