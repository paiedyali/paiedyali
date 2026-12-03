"""Offline checks: no real mail, no database or Stripe calls."""
import unittest
from unittest.mock import patch
import os
import smtplib
from entreprise_identity import valid_siret, password_hash, digest, send_token
from entreprise_subscription import password_ok

class IdentityTests(unittest.TestCase):
    def test_siret_checksum(self):
        self.assertTrue(valid_siret("93997360800010"))
        for s in ("93997360800011","00000000000000","123","abcdefghijk123"):
            self.assertFalse(valid_siret(s))
    def test_password(self):
        p="test-pass-very-long"
        a,b=password_hash(p),password_hash(p)
        self.assertNotEqual(a,b)
        self.assertTrue(password_ok(p,a))
        self.assertFalse(password_ok("wrong",a))
        with self.assertRaises(ValueError): password_hash("short")
    def test_token_digest(self):
        self.assertEqual(len(digest("test-token")),64)
        self.assertNotEqual(digest("test-token"),digest("other"))
    @patch.dict(os.environ,{"SMTP_HOST":"smtp.example.invalid","SMTP_PORT":"465","SMTP_USER":"notification@example.invalid","SMTP_PASSWORD":"test-only","SMTP_FROM":"notification@example.invalid"})
    @patch("entreprise_identity.smtplib.SMTP_SSL")
    def test_mail_message(self,smtp):
        server=smtp.return_value.__enter__.return_value
        server.send_message.return_value={}
        send_token("client@example.invalid","one-use-token","verify","https://example.invalid")
        server.login.assert_called_once_with("notification@example.invalid","test-only")
        msg=server.send_message.call_args.args[0]
        self.assertEqual(msg["To"],"client@example.invalid")
        self.assertIn("verify=one-use-token",msg.get_content())
        self.assertEqual(msg["Reply-To"],"contact@paiedyali.fr")
        server.send_message.return_value={"client@example.invalid":(550,b"refused")}
        with self.assertRaises(smtplib.SMTPRecipientsRefused):
            send_token("client@example.invalid","another-token","verify","https://example.invalid")
