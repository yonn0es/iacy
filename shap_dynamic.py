"""Explication locale du pipeline exact, calibration comprise."""
from io import BytesIO
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from functools import lru_cache

FILES={'random_forest':'random_forest_final_pipeline.joblib','random_forest_calibre':'random_forest_calibration_finale.joblib','mlp':'mlp_final_pipeline.joblib','mlp_calibre':'mlp_calibration_finale.joblib'}

@lru_cache(maxsize=2)
def load(root,name):
    model=joblib.load(root/'modeles'/FILES[name])
    features=list(model.feature_names_in_)
    df=pd.read_csv(root/'data'/'entrainement_6_classes.csv')
    train,_=train_test_split(df,test_size=.2,random_state=0,stratify=df['attack_cat'])
    ref=train.sample(n=min(30,len(train)),random_state=0)[features]
    return model,features,ref

def explain(root,name,row,classe):
    model,features,ref=load(root,name)
    cats={'proto','service','state'}
    def normalize(a):
        df=pd.DataFrame(a,columns=features)
        for c in features:
            df[c]=df[c].astype(str) if c in cats else pd.to_numeric(df[c],errors='raise')
        return df
    idx=list(model.classes_).index(classe)
    def predict(a):
        return model.predict_proba(normalize(a))[:,idx]
    row=normalize(row[features].to_numpy())
    # Kernel SHAP operates on original features, including categorical strings.
    explainer=shap.KernelExplainer(predict,ref.to_numpy(dtype=object))
    values=np.asarray(explainer.shap_values(row.to_numpy(dtype=object),nsamples=400,l1_reg='num_features(15)')).reshape(-1)
    base=float(explainer.expected_value)
    probability=float(predict(row.to_numpy())[0])
    error=abs(base+values.sum()-probability)
    exp=shap.Explanation(values=values,base_values=base,data=row.iloc[0].to_numpy(),feature_names=features)
    shap.plots.waterfall(exp,max_display=12,show=False)
    fig=plt.gcf(); fig.set_size_inches(11,7)
    buf=BytesIO(); fig.savefig(buf,format='png',dpi=150,bbox_inches='tight'); plt.close(fig)
    table=pd.DataFrame({'Caractéristique':features,'Valeur':row.iloc[0].astype(str).tolist(),'Contribution (points de %)':values*100})
    table=table.iloc[np.argsort(-np.abs(values))].reset_index(drop=True)
    return {'image':buf.getvalue(),'table':table,'base':base,'probability':probability,'error':float(error)}
