import unittest
from entreprise_billing import paid_access,test_key
from entreprise_promo import checkout_transition
from copy import deepcopy

class BillingTests(unittest.TestCase):
    def setUp(self):
        self.s={"id":"sub_test","livemode":False,"status":"active","customer":"cus_test","metadata":{"siret":"123"},"items":{"data":[{"quantity":1,"price":{"id":"price_test"}}]},"current_period_end":2000,"latest_invoice":{"status":"paid","paid":True,"amount_paid":2280,"customer":"cus_test","subscription":"sub_test"}}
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
