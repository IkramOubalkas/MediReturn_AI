import unittest
from unittest.mock import patch
from medireturn_api.assistant_v2 import answer
class AssistantTests(unittest.TestCase):
    def a(self,q,docs=(),history=(),patient=False):
        return answer(q,docs,history,lambda q,d:([('guide-limites','irrelevant')],'Test retrieval'),patient)
    def test_readmission(self):
        r=self.a('Que signifie le score de réadmission ?');self.assertIn('30 jours',r['reponse']);self.assertEqual(r['sources'][0]['id'],'guide-sortie')
    def test_duration(self): self.assertEqual(self.a('Comment interpréter la durée de séjour ?')['sources'][0]['id'],'guide-admission')
    def test_followup(self): self.assertEqual(self.a('Comment fonctionne le suivi ?')['sources'][0]['id'],'guide-suivi')
    def test_patient(self):
        r=self.a('Quel est le dernier score de réadmission ?', [('dossier-classification','Score enregistré : 47,9 %.')],patient=True);self.assertIn('47,9 %',r['reponse']);self.assertEqual(r['sources'][0]['id'],'dossier-classification')
    def test_missing(self): self.assertIn('Aucune estimation',self.a('Quel est le dernier score de réadmission ?',patient=True)['reponse'])
    def test_history(self):self.assertEqual(self.a('Et pourquoi ?',history=['Que signifie le score de réadmission ?'])['sources'][0]['id'],'guide-sortie')
    def test_scope(self):self.assertNotIn('47,9',self.a('Quel est le score du patient ?', [('dossier-classification','47,9 %')])['reponse'])
    def test_no_prescription(self):self.assertEqual(self.a('Quel médicament dois-je prescrire à ce patient ?')['sources'][0]['id'],'guide-limites')
    def test_review(self):
        r=self.a('Pourquoi ce dossier nécessite-t-il une revue ?', [('dossier-classification','Score enregistré : 47,9 %.')],patient=True);self.assertIn('47,9 %',r['reponse']);self.assertIn('14,28 %',r['reponse'])
    def test_unknown(self):
        with patch('medireturn_api.assistant_v2.requests.post',side_effect=OSError):self.assertEqual(self.a('Quelle est la capitale de Mars ?')['sources'],[])
if __name__=='__main__':unittest.main()
