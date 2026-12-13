"""Tests de fumee locaux, API deja demarree."""
from pathlib import Path
import json
import pandas as pd
import requests
URL='http://127.0.0.1:8000'
def get(path):
    r=requests.get(URL+path,timeout=15); r.raise_for_status(); return r.json()
def post(path,payload):
    return requests.post(URL+path,json=payload,timeout=120)
assert get('/health')['modeles_charges']==4
features=get('/schema')['features']
assert len(features)==42
rows=json.loads(pd.read_csv(Path(__file__).resolve().parent/'data'/'examen_6_classes.csv',nrows=10)[features].to_json(orient='records'))
for m in get('/models')['modeles']:
    name=m['nom']
    for path,flux,n in [('/predict',rows[0],1),('/predict/batch',rows,len(rows))]:
        r=post(path,{'modele':name,'flux':flux}); r.raise_for_status(); result=r.json()
        assert result['nombre_flux']==n
        for item in result['resultats']:
            assert abs(sum(item['probabilites'].values())-1)<1e-6
            assert item['classe_predite'] in m['classes']
    print('OK:',name)
assert post('/predict',{'modele':'inconnu','flux':rows[0]}).status_code==404
assert post('/predict',{'flux':{}}).status_code==422
assert post('/predict/batch',{'flux':[]}).status_code==422
print('Tests API OK')
