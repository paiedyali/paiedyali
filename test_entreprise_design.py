import unittest
from entreprise_design import ARTICLES,search_articles,normalize

class DesignTests(unittest.TestCase):
    def test_help_search(self):
        self.assertEqual(len(ARTICLES),10)
        self.assertTrue(search_articles("SIREN"))
        self.assertTrue(search_articles("mot de passe"))
        self.assertEqual(search_articles("résiliation"),search_articles("RESILIATION"))
        self.assertEqual(search_articles(""),list(ARTICLES))
        self.assertEqual(search_articles("xyz-no-match"),[])
    def test_categories(self):
        self.assertEqual(len(set(a[0] for a in ARTICLES)),6)
