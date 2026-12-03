import ast
import unittest
from pathlib import Path
from report_pdf import make_report
import fitz

class ReportTests(unittest.TestCase):
    def test_quadra_report_call_has_no_removed_software_reference(self):
        tree=ast.parse(Path("entreprise.py").read_text(encoding="utf-8"))
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="make_report"]
        self.assertEqual(len(calls),1)
        self.assertFalse(any(isinstance(n,ast.Name) and n.id=="software" for n in ast.walk(calls[0])))
    def test_report_with_annual_tax_and_btp(self):
        e={"name":"Salarié test","mat":"2","gross":200000,"net":157263,"pas":819,"cost":309151,"sal":41918,"pat":109151,"annual_ta":187,"groups":{"URSSAF":[32841,53400],"RETRAITE":[7459,11178],"PREVOYANCE":[1618,3924],"MUTUELLE":[0,0],"AUTRES":[0,40649]}}
        result=make_report("00000000000000","11/2026",[e],company_name="Entreprise test")
        self.assertTrue(result.startswith(b"%PDF"))
        with fitz.open(stream=result,filetype="pdf") as doc:
            first=doc[0].get_text()
            for expected in ("3 089,64","1 508,82","1 517,01","2 000,00","1 572,63","8,19"):
                self.assertIn(expected,first)
            self.assertNotIn("Solde TA",first)
            self.assertNotIn("Prévoyance (",first)
            for share in ("57,0 %","12,4 %","3,7 %","26,9 %"):
                self.assertIn(share,first)
            text=" ".join(p.get_text() for p in doc)
            for expected in ("3 089,64","1 091,51","419,18","1 510,69","1,87"):
                self.assertIn(expected,text)
