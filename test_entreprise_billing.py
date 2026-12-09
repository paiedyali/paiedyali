import unittest
from entreprise_billing import paid_access,test_key,require_key,tax_options
from unittest.mock import patch
from entreprise_promo import checkout_transition
from copy import deepcopy

class BillingTests(unittest.TestCase):
    def setUp(self):
        self.s={"id":"sub_test","livemode":False,"status":"active","customer":"cus_test","metadata":{"siren":"123"},"items":{"data":[{"quantity":1,"price":{"id":"price_test"}}]},"current_period_end":2000,"latest_invoice":{"status":"paid","paid":True,"amount_paid":2280,"customer":"cus_test","subscription":"sub_test"}}
    def access(self,s):
        return paid_access(s,"cus_test","123","price_test",now=1000)
    def test_paid(self):
        self.assertTrue(self.access(self.s))
    def test_denied(self):
        for key,value in [("livemode",True),("status","past_due"),("status","trialing"),("customer","wrong"),("metadata",{}),("current_period_end",1000),("pause_collection",{"behavior":"void"}),("latest_invoice",None)]:
            s=deepcopy(self.s);s[key]=value
            self.assertFalse(self.access(s),key)
        for key,value in [("paid",False),("amount_paid",0),("status","open"),("subscription","wrong")]:
            s=deepcopy(self.s);s["latest_invoice"][key]=value
            self.assertFalse(self.access(s),key)
        s=deepcopy(self.s);s["items"]["data"][0]["price"]["id"]="wrong"
        self.assertFalse(self.access(s))
    def test_test_key(self):
        test_key("sk_test_example")
        for key in ("sk_live_example","", "pk_test_example"):
            with self.assertRaises(ValueError):test_key(key)
    def test_checkout_transition(self):
        s={"livemode":False,"mode":"subscription","status":"complete","payment_status":"paid","subscription":"sub_test"}
        self.assertEqual(checkout_transition(s),"paid")
        s["payment_status"]="unpaid"
        self.assertIsNone(checkout_transition(s))
        s.update(status="expired",subscription=None)
        self.assertEqual(checkout_transition(s),"expired")
        s["livemode"]=True
        self.assertIsNone(checkout_transition(s))

    def test_live_gate(self):
        with patch.dict("os.environ",{"ENTREPRISE_LIVE_ENABLED":"0"}):
            with self.assertRaises(ValueError):
                require_key("sk_live_example",True)
        with patch.dict("os.environ",{"ENTREPRISE_LIVE_ENABLED":"1"}):
            require_key("rk_live_example",True)
            with self.assertRaises(ValueError):
                require_key("sk_test_example",True)

    def test_live_paid_access_isolated(self):
        self.s["livemode"]=True
        self.s["latest_invoice"].update(livemode=True,customer_address={"country":"FR"})
        self.assertTrue(paid_access(self.s,"cus_test","123","price_test",now=1000,live=True))
        self.assertFalse(self.access(self.s))
        self.s["latest_invoice"]["customer_address"]["country"]="BE"
        self.assertFalse(paid_access(self.s,"cus_test","123","price_test",now=1000,live=True))

    def test_fixed_vat(self):
        with patch.dict("os.environ",{"ENTREPRISE_LIVE_TAX_RATE":"txr_example"}):
            with patch("entreprise_billing.stripe.TaxRate.retrieve",return_value={"id":"txr_example","livemode":True,"active":True,"percentage":20,"inclusive":False,"country":"FR"}) as retrieve:
                self.assertEqual(tax_options("rk_live_example",True),{"line_item":{"tax_rates":["txr_example"]}})
                retrieve.return_value["percentage"]=10
                with self.assertRaises(ValueError):
                    tax_options("rk_live_example",True)

    def test_async_sepa_reservation(self):
        session={"livemode":True,"mode":"subscription","status":"complete","payment_status":"unpaid","subscription":"sub_live","customer":"cus_live"}
        sub={"id":"sub_live","customer":"cus_live","livemode":True,"status":"incomplete","latest_invoice":{"status":"open","amount_paid":0}}
        self.assertIsNone(checkout_transition(session,live=True,subscription=sub))
        sub["status"]="incomplete_expired"
        self.assertIsNone(checkout_transition(session,live=True,subscription=sub))
        sub["latest_invoice"]["status"]="void"
        self.assertEqual(checkout_transition(session,live=True,subscription=sub),"expired")
        sub["latest_invoice"]["amount_paid"]=100
        self.assertIsNone(checkout_transition(session,live=True,subscription=sub))
        sub["latest_invoice"]["amount_paid"]=0
        sub["customer"]="wrong"
        self.assertIsNone(checkout_transition(session,live=True,subscription=sub))

    def test_checkout_vat_id_optional(self):
        from entreprise_billing import checkout_customer_options
        opts=checkout_customer_options()
        self.assertFalse(opts["tax_id_collection"]["enabled"])
        self.assertEqual(opts["billing_address_collection"],"required")
        self.assertEqual(opts["customer_update"]["address"],"auto")

    def test_sepa_initial_invoice_payment(self):
        session={"livemode":True,"mode":"subscription","status":"complete","payment_status":"unpaid","subscription":"sub_live","customer":"cus_live"}
        invoice={"billing_reason":"subscription_create","subscription":"sub_live","customer":"cus_live","livemode":True,"status":"paid","paid":True,"amount_paid":2280}
        sub={"id":"sub_live","customer":"cus_live","livemode":True,"status":"active","latest_invoice":invoice}
        self.assertEqual(checkout_transition(session,live=True,subscription=sub),"paid")
        for key,value in [("billing_reason","subscription_cycle"),("status","open"),("paid",False),("amount_paid",0),("customer","other"),("subscription","other"),("livemode",False)]:
            modified=deepcopy(sub);modified["latest_invoice"][key]=value
            self.assertIsNone(checkout_transition(session,live=True,subscription=modified),key)
    def test_sepa_processing_cannot_access(self):
        for status in ("open","uncollectible","void"):
            s=deepcopy(self.s);s["latest_invoice"].update(status=status,paid=False,amount_paid=0)
            self.assertFalse(self.access(s))

    def test_launch_card_only(self):
        from entreprise_billing import checkout_payment_methods
        with patch.dict("os.environ",{"ENTREPRISE_TEST_SEPA":"1"}):
            self.assertEqual(checkout_payment_methods(True),["card"])
            self.assertEqual(checkout_payment_methods(False),["card","sepa_debit"])
        with patch.dict("os.environ",{"ENTREPRISE_TEST_SEPA":"0"}):
            self.assertEqual(checkout_payment_methods(False),["card"])
