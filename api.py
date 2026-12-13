"""Sentinel-XDR: API locale de classification de flux tabulaires."""
from pathlib import Path
from contextlib import asynccontextmanager
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
FILES = {'random_forest':'random_forest_final_pipeline.joblib', 'random_forest_calibre':'random_forest_calibration_finale.joblib', 'mlp':'mlp_final_pipeline.joblib', 'mlp_calibre':'mlp_calibration_finale.joblib'}
MODELS = {}
FEATURES = []
CAT = ['proto','service','state']

@asynccontextmanager
async def lifespan(app):
    try:
        for name, filename in FILES.items():
            MODELS[name] = joblib.load(ROOT / 'modeles' / filename)
            print('Modele charge:', name)
        FEATURES[:] = list(MODELS['random_forest'].feature_names_in_)
        for name, model in MODELS.items():
            if list(model.feature_names_in_) != FEATURES:
                raise ValueError(f'Schema incompatible: {name}')
        yield
    finally:
        MODELS.clear()
        FEATURES.clear()

app = FastAPI(title='Sentinel-XDR', version='1.0', lifespan=lifespan)

class Single(BaseModel):
    modele: str = 'random_forest_calibre'
    flux: dict[str, float | str]

class Batch(BaseModel):
    modele: str = 'random_forest_calibre'
    flux: list[dict[str, float | str]] = Field(min_length=1, max_length=5000)

@app.get('/')
def root():
    return {'application':'Sentinel-XDR','documentation':'/docs'}

@app.get('/health')
def health():
    return {'status':'online','modeles_charges':len(MODELS),'nombre_features':len(FEATURES)}

@app.get('/models')
def models():
    return {'modeles':[{'nom':n,'calibre':n.endswith('_calibre'),'classes':m.classes_.tolist()} for n,m in MODELS.items()]}

@app.get('/schema')
def schema():
    return {'features':FEATURES,'nombre_features':len(FEATURES),'colonnes_categorielles':CAT,'colonnes_numeriques':[c for c in FEATURES if c not in CAT]}

def analyse(name, rows):
    if name not in MODELS:
        raise HTTPException(404, 'Modele inconnu')
    df = pd.DataFrame(rows)
    missing = [c for c in FEATURES if c not in df]
    if missing:
        raise HTTPException(422, {'colonnes_manquantes':missing})
    df = df[FEATURES].copy()
    if df.isna().any().any():
        raise HTTPException(422, 'Valeurs manquantes')
    try:
        for c in FEATURES:
            if c in CAT:
                df[c] = df[c].astype(str)
            else:
                df[c] = pd.to_numeric(df[c], errors='raise')
                if not np.isfinite(df[c]).all():
                    raise ValueError(c)
    except (ValueError, TypeError, OverflowError) as e:
        raise HTTPException(422, f'Valeur invalide: {e}') from e
    model = MODELS[name]
    start = perf_counter()
    p = model.predict_proba(df)
    ms = (perf_counter()-start)*1000
    if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1),1):
        raise HTTPException(500, 'Probabilites invalides')
    classes = model.classes_
    results = []
    for i, row in enumerate(p):
        pred = str(classes[row.argmax()])
        results.append({'indice':i,'classe_predite':pred,'attaque_detectee':pred!='Normal','confiance':float(row.max()),'probabilites':{str(c):float(v) for c,v in zip(classes,row)}})
    attacks = sum(r['attaque_detectee'] for r in results)
    return {'modele':name,'nombre_flux':len(results),'nombre_attaques':attacks,'nombre_normaux':len(results)-attacks,'temps_inference_ms':round(ms,3),'resultats':results}

@app.post('/predict')
def predict(req: Single):
    return analyse(req.modele,[req.flux])

@app.post('/predict/batch')
def batch(req: Batch):
    return analyse(req.modele,req.flux)
