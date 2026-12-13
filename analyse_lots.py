"""Sélection reproductible et agrégation des réponses de l'API."""
import json
import pandas as pd

def selectionner(df, mode, n):
    n=min(n,len(df))
    if mode=='Fichier complet' or n==len(df): return df.reset_index(drop=True)
    if mode=='Séquentiel': return df.head(n).reset_index(drop=True)
    if mode=='Aléatoire': return df.sample(n=n,random_state=42).reset_index(drop=True)
    if mode!='Stratifié': raise ValueError('Mode inconnu.')
    if 'attack_cat' not in df or df.attack_cat.isna().any():
        raise ValueError('Le mode stratifié nécessite les classes réelles (attack_cat). Choisissez Aléatoire sinon.')
    groups=list(df.groupby('attack_cat',sort=True))
    if n<len(groups): raise ValueError('Choisissez au moins autant de flux que de classes.')
    # Au moins un flux par classe, puis allocation proportionnelle des places restantes.
    quotas=[1]*len(groups)
    capacities=[len(g)-1 for _,g in groups]
    remaining=n-len(groups)
    total=sum(capacities)
    targets=[remaining*c/total if total else 0 for c in capacities]
    for i,v in enumerate(targets): quotas[i]+=int(v)
    for i in sorted(range(len(groups)),key=lambda i:targets[i]-int(targets[i]),reverse=True):
        if sum(quotas)==n: break
        if quotas[i]<len(groups[i][1]): quotas[i]+=1
    return pd.concat([g.sample(n=q,random_state=42) for (_,g),q in zip(groups,quotas)]).sample(frac=1,random_state=42).reset_index(drop=True)

def analyser_lots(x, model, call, progress=lambda done,total:None, taille=5000):
    if x.empty or not 1<=taille<=5000: raise ValueError('Lot vide ou taille invalide.')
    result={'modele':model,'nombre_flux':0,'nombre_attaques':0,'nombre_normaux':0,'temps_inference_ms':0.,'resultats':[]}
    for start in range(0,len(x),taille):
        batch=x.iloc[start:start+taille]
        r=call('/predict/batch',{'modele':model,'flux':json.loads(batch.to_json(orient='records',double_precision=15))})
        if r['modele']!=model or len(r['resultats'])!=len(batch) or r['nombre_flux']!=len(batch): raise ValueError('Réponse API incohérente.')
        for j,row in enumerate(r['resultats']):
            if row['indice']!=j: raise ValueError('Ordre des prédictions inattendu.')
            result['resultats'].append(dict(row,indice=start+j))
        for k in ('nombre_flux','nombre_attaques','nombre_normaux','temps_inference_ms'): result[k]+=r[k]
        progress(result['nombre_flux'],len(x))
    result['temps_inference_ms']=round(result['temps_inference_ms'],3)
    return result
