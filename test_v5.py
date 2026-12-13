import unittest
import pandas as pd
from analyse_lots import selectionner, analyser_lots
class Tests(unittest.TestCase):
    def test_selection(self):
        df=pd.DataFrame({'attack_cat':['Normal']*90+['DoS']*9+['Generic'],'x':range(100)})
        a=selectionner(df,'Stratifié',20)
        self.assertEqual(len(a),20); self.assertEqual(a.attack_cat.nunique(),3); self.assertEqual(a.x.nunique(),20)
        self.assertFalse(selectionner(df,'Aléatoire',20).x.equals(df.head(20).x))
        self.assertEqual(len(selectionner(df,'Fichier complet',1)),100)
    def test_lots(self):
        sizes=[]
        def fake(path,payload):
            n=len(payload['flux']); sizes.append(n)
            return dict(modele=payload['modele'],nombre_flux=n,nombre_attaques=0,nombre_normaux=n,temps_inference_ms=1,resultats=[{'indice':i} for i in range(n)])
        r=analyser_lots(pd.DataFrame({'x':range(53813)}),'mlp',fake)
        self.assertEqual(sizes,[5000]*10+[3813]); self.assertEqual(r['nombre_flux'],53813)
        self.assertEqual([x['indice'] for x in r['resultats']],list(range(53813)))
if __name__=='__main__': unittest.main()
