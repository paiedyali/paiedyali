import hashlib
import unittest
from entreprise_subscription import password_ok, valid_subscription

class SubscriptionTests(unittest.TestCase):
    def test_password(self):
        salt=bytes.fromhex("aabbccddeeff00112233445566778899")
        digest=hashlib.scrypt(b"test-password",salt=salt,n=16384,r=8,p=1,dklen=32).hex()
        encoded=salt.hex()+":"+digest
        self.assertTrue(password_ok("test-password",encoded))
        self.assertFalse(password_ok("wrong",encoded))
        self.assertFalse(password_ok("test-password","bad"))
    def test_access(self):
        subscription={"customer":"cus_test","status":"active","metadata":{"siret":"12345678901234"},"items":{"data":[{"quantity":1,"price":{"id":"price_test"}}]}}
        args=("cus_test","12345678901234","price_test")
        self.assertTrue(valid_subscription(subscription,*args))
        for status in ("trialing","past_due","unpaid","canceled","incomplete","paused"):
            self.assertFalse(valid_subscription(dict(subscription,status=status),*args))
        self.assertFalse(valid_subscription(subscription,"cus_other",args[1],args[2]))
        self.assertFalse(valid_subscription(subscription,args[0],"00000000000000",args[2]))
        self.assertFalse(valid_subscription(subscription,args[0],args[1],"price_other"))
