"""Sentinel-XDR — interface locale."""
from pathlib import Path
import json
from datetime import datetime
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
from analyse_lots import selectionner, analyser_lots

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'resultats' / 'sprint_06'
API = 'http://127.0.0.1:8000'
NAMES = {'random_forest':'Random Forest · Initial', 'random_forest_calibre':'Random Forest · Calibré', 'mlp':'MLP · Initial', 'mlp_calibre':'MLP · Calibré'}
COLORS = {'Normal':'#34d399','DoS':'#fb7185','Exploits':'#f97316','Fuzzers':'#a78bfa','Generic':'#38bdf8','Reconnaissance':'#facc15'}
st.set_page_config(page_title='Sentinel-XDR', page_icon='🛡️', layout='wide')
css = ROOT/'assets'/'style.css'
if css.exists(): st.markdown('<style>'+css.read_text(encoding='utf-8')+'</style>', unsafe_allow_html=True)

def call(path, payload=None):
    r = requests.get(API+path, timeout=15) if payload is None else requests.post(API+path,json=payload,timeout=120)
    if not r.ok: raise ValueError(f'API {r.status_code}: {r.text[:1000]}')
    return r.json()

def heading(title, subtitle):
    st.title(title)
    st.caption(subtitle)

def chart(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=15,r=15,t=30,b=15), font=dict(color='#cbd5e1'), legend_title_text='')
    st.plotly_chart(fig,use_container_width=True)

def metrics(r):
    a,b,c,d=st.columns(4)
    a.metric('Flux analysés',r['nombre_flux'])
    b.metric('Menaces prédites',r['nombre_attaques'])
    c.metric('Flux normaux',r['nombre_normaux'])
    d.metric('Inférence',f"{r['temps_inference_ms']} ms")

def distribution(t):
    counts=t['classe_predite'].value_counts().rename_axis('Classe').reset_index(name='Flux')
    a,b=st.columns(2)
    with a:
        with st.container(border=True):
            st.subheader('Répartition des flux')
            chart(px.pie(counts,names='Classe',values='Flux',hole=.68,color='Classe',color_discrete_map=COLORS))
    with b:
        with st.container(border=True):
            st.subheader('Distribution par classe')
            chart(px.bar(counts,x='Flux',y='Classe',orientation='h',color='Classe',color_discrete_map=COLORS))

st.sidebar.markdown('## 🛡️ SENTINEL-XDR')
st.sidebar.caption('NETWORK INTELLIGENCE / SOC LAB')
try:
    health=call('/health')
    models=[m['nom'] for m in call('/models')['modeles']]
    schema=call('/schema')
except (requests.RequestException,ValueError) as e:
    st.error(f'API indisponible : {e}. Lancez Uvicorn dans un autre terminal.')
    st.stop()
st.sidebar.success(f"API connectée · {health['modeles_charges']} configurations")
st.sidebar.divider()
def reset_analysis():
    for key in ('analysis','analysis_meta','alert_classes','alert_threshold','detail_flux','analysis_inputs','shap_result','shap_flux'):
        st.session_state.pop(key,None)
    st.session_state.pop('shap_view',None)
    st.session_state.pop('performance_view',None)
    st.session_state['navigation']='Analyse réseau'

st.sidebar.button('Nouvelle analyse',on_click=reset_analysis,use_container_width=True)
page=st.sidebar.radio('ESPACE DE TRAVAIL',['Vue globale','Analyse réseau','Menaces détectées','Explicabilité SHAP','Performances','Schéma des données'],key='navigation')
st.sidebar.divider()
st.sidebar.caption('Prototype académique · Analyse CSV · Sans capture en direct')
analysis=st.session_state.get('analysis')
def context():
    meta=st.session_state.get('analysis_meta',{})
    if meta:
        st.caption(f"Analyse du {meta['date']} · {meta['source']} · {NAMES.get(meta['model'],meta['model'])}")

def evaluation(t):
    if 'classe_reelle' not in t or not t.classe_reelle.isin(COLORS).all():
        st.info('Classes réelles absentes ou incomplètes : évaluation indisponible.')
        return
    real=t.classe_reelle; pred=t.classe_predite
    normal=real.eq('Normal'); attack=~normal
    a,b,c=st.columns(3)
    a.metric('Accuracy',f'{real.eq(pred).mean():.2%}')
    b.metric('FPR',f'{pred[normal].ne("Normal").mean():.2%}' if normal.any() else 'Non défini')
    c.metric('FNR',f'{pred[attack].eq("Normal").mean():.2%}' if attack.any() else 'Non défini')
    st.dataframe(pd.crosstab(real,pred),use_container_width=True)

if page=='Vue globale':
    heading('Vue globale','Supervision des analyses réseau et état du système')
    if analysis:
        r,t=analysis
        context()
        st.caption('Dernière analyse · '+NAMES.get(r['modele'],r['modele']))
        metrics(r); distribution(t)
        st.subheader('Aperçu des prédictions')
        st.dataframe(t.head(10),use_container_width=True,hide_index=True)
    else:
        a,b,c=st.columns(3)
        a.metric('Configurations disponibles',len(models)); b.metric('Caractéristiques',schema['nombre_features']); c.metric('Classes',6)
        st.info('Aucune analyse lancée. Ouvrez Analyse réseau pour commencer.')
    st.caption('Les indicateurs concernent uniquement la session actuelle.')
elif page=='Analyse réseau':
    heading('Analyse réseau','Importez des flux et sélectionnez votre moteur de détection.')
    with st.container(border=True):
        st.subheader('Configuration de l’analyse')
        a,b=st.columns(2)
        with a: model=st.selectbox('Modèle',models,index=models.index('random_forest_calibre') if 'random_forest_calibre' in models else 0,format_func=lambda m:NAMES.get(m,m))
        with b:
            mode=st.selectbox('Mode de sélection',['Aléatoire','Stratifié','Séquentiel','Fichier complet'])
            limit=st.number_input('Nombre de flux',1,1000000,100,disabled=mode=='Fichier complet')
        source=st.radio('Source des données',['CSV personnel','Exemple du jeu de test'],horizontal=True)
        uploaded=st.file_uploader('Importer un fichier CSV',type=['csv']) if source=='CSV personnel' else None
        st.caption('42 caractéristiques attendues · Traitement automatique par lots de 5 000 flux')
        if st.button('Lancer l’analyse',type='primary',use_container_width=True):
            for key in ('analysis','analysis_meta','alert_classes','alert_threshold','detail_flux','analysis_inputs','shap_result','shap_flux'):
                st.session_state.pop(key,None)
            try:
                if source=='CSV personnel' and uploaded is None: raise ValueError('Importez un CSV.')
                file=uploaded if source=='CSV personnel' else ROOT/'data'/'examen_6_classes.csv'
                if uploaded is not None: uploaded.seek(0)
                df=pd.read_csv(file)
                df=selectionner(df,mode,int(limit))
                if df.empty: raise ValueError('CSV vide.')
                missing=set(schema['features'])-set(df.columns)
                if missing: raise ValueError('Colonnes manquantes : '+', '.join(sorted(missing)))
                x=df[schema['features']]
                if x.isna().any().any(): raise ValueError('Le CSV contient des valeurs manquantes.')
                progress=st.progress(0,text='Analyse en cours…')
                result=analyser_lots(x,model,call,lambda done,total: progress.progress(done/total,text=f'{done:,} / {total:,} flux analysés'))
                table=pd.json_normalize(result['resultats'])
                if 'attack_cat' in df: table['classe_reelle']=df['attack_cat'].to_numpy()
                st.session_state['analysis']=(result,table)
                st.session_state['analysis_inputs']=x.reset_index(drop=True).copy()
                st.session_state['analysis_meta']={'date':datetime.now().strftime('%d/%m/%Y %H:%M:%S'),'source':uploaded.name if uploaded is not None else 'Dataset de test','model':model,'mode':mode}
                st.success('Analyse terminée.')
            except (OSError,ValueError,requests.RequestException) as e: st.error(str(e))
    if 'analysis' in st.session_state:
        r,t=st.session_state['analysis']
        context()
        st.subheader('Dernière analyse · '+NAMES.get(r['modele'],r['modele']))
        metrics(r); distribution(t)
        tab1,tab2,tab3=st.tabs(['Prédictions','Détail du flux','Évaluation'])
        with tab1:
            st.dataframe(t,use_container_width=True,hide_index=True)
            st.download_button('Exporter les prédictions',t.to_csv(index=False).encode('utf-8'),'predictions.csv','text/csv')
        with tab2:
            i=st.selectbox('Flux',list(t.index),format_func=lambda i:f'Flux {i}',key='detail_flux')
            st.metric('Classe prédite',str(t.loc[i,'classe_predite']))
            probs=t.loc[i,[c for c in t if c.startswith('probabilites.')]].astype(float)
            probs.index=probs.index.str.replace('probabilites.','',regex=False)
            p=probs.rename_axis('Classe').reset_index(name='Probabilité')
            chart(px.bar(p,x='Classe',y='Probabilité',color='Classe',color_discrete_map=COLORS).update_yaxes(tickformat='.0%',range=[0,1]))
        with tab3:
            evaluation(t)
        st.caption('Une prédiction n’est pas une preuve d’incident. Les probabilités restent imparfaites.')
elif page=='Menaces détectées':
    heading('Menaces détectées','Exploration des alertes potentielles de la dernière analyse.')
    if not analysis: st.info('Lancez une analyse réseau pour afficher les résultats.')
    else:
        r,t=analysis
        context()
        st.caption('Modèle : '+NAMES.get(r['modele'],r['modele']))
        threats=t[t.classe_predite!='Normal'].copy()
        classes=sorted(threats.classe_predite.unique())
        selected=st.multiselect('Familles de menaces',classes,default=classes,key='alert_classes')
        filtered=threats[threats.classe_predite.isin(selected)]
        if 'confiance' in filtered:
            threshold=st.slider('Confiance minimale',0.0,1.0,0.0,.05,key='alert_threshold')
            filtered=filtered[filtered.confiance>=threshold]
        st.metric('Alertes potentielles affichées',len(filtered))
        filtered=filtered.copy()
        filtered['validation']='Non vérifié'
        if 'classe_reelle' in filtered:
            known=filtered.classe_reelle.isin(COLORS)
            filtered.loc[known & filtered.classe_reelle.eq('Normal'),'validation']='Faux positif'
            filtered.loc[known & filtered.classe_reelle.ne('Normal'),'validation']='Vrai positif (binaire)'
            filtered.loc[known & filtered.classe_reelle.ne('Normal') & filtered.classe_reelle.ne(filtered.classe_predite),'validation']='Vrai positif · famille incorrecte'
        status=st.multiselect('Validation',sorted(filtered.validation.unique()),default=sorted(filtered.validation.unique()))
        filtered=filtered[filtered.validation.isin(status)]
        a,b,c=st.columns(3)
        a.metric('Vrais positifs',int(filtered.validation.str.startswith('Vrai positif').sum()))
        b.metric('Faux positifs',int(filtered.validation.eq('Faux positif').sum()))
        c.metric('Non vérifiés',int(filtered.validation.eq('Non vérifié').sum()))
        cols=['indice','classe_predite','confiance','validation']+(['classe_reelle'] if 'classe_reelle' in filtered else [])
        st.dataframe(filtered[cols],use_container_width=True,hide_index=True,column_config={'indice':'Flux','classe_predite':'Prédiction','classe_reelle':'Classe réelle','validation':'Validation','confiance':st.column_config.NumberColumn('Confiance',format='percent')})
        with st.expander('Toutes les probabilités'):
            st.dataframe(filtered,use_container_width=True,hide_index=True,column_config={c:st.column_config.NumberColumn(c.replace('probabilites.',''),format='percent') for c in filtered if c.startswith('probabilites.') or c=='confiance'})
        st.download_button('Exporter les alertes',filtered.to_csv(index=False).encode('utf-8'),'alertes.csv','text/csv')
elif page=='Explicabilité SHAP':
    heading('Explicabilité IA','Comprendre les contributions des caractéristiques réseau.')
    view=st.radio('Type de résultats',['Analyse courante','Archives du sprint 6'],horizontal=True,key='shap_view')
    if view=='Analyse courante':
        if not analysis: st.info('Aucune analyse effectuée. Lancez une analyse réseau.')
        else:
            context()
            r,t=analysis
            inputs=st.session_state.get('analysis_inputs')
            if inputs is None:
                st.info('Relancez une analyse pour conserver les caractéristiques des flux.')
            else:
                i=st.selectbox('Flux à expliquer',list(t.index),format_func=lambda i:f"Flux {t.loc[i,'indice']} · {t.loc[i,'classe_predite']}",key='shap_flux')
                a,b,c=st.columns(3)
                a.metric('Classe prédite',t.loc[i,'classe_predite'])
                b.metric('Confiance',f"{t.loc[i,'confiance']:.2%}")
                c.metric('Classe réelle',str(t.loc[i,'classe_reelle']) if 'classe_reelle' in t else 'Inconnue')
                if st.button('Expliquer cette prédiction',type='primary'):
                    st.session_state.pop('shap_result',None)
                    try:
                        from shap_dynamic import explain
                        with st.spinner('Calcul des contributions SHAP…'):
                            result=explain(ROOT,r['modele'],inputs.iloc[[i]],str(t.loc[i,'classe_predite']))
                        if abs(result['probability']-float(t.loc[i,'confiance']))>1e-5:
                            raise ValueError('La probabilité locale diffère de celle de l’API. Vérifiez les fichiers des modèles.')
                        st.session_state['shap_result']=(i,result)
                    except Exception as e:
                        st.error(f'Explication indisponible : {e}')
                saved=st.session_state.get('shap_result')
                if saved is not None and saved[0]==i:
                    result=saved[1]
                    st.image(result['image'])
                    st.caption(f"Référence : {result['base']:.2%} · Prédiction : {result['probability']:.2%} · Erreur de reconstruction : {result['error']:.6f}")
                    st.dataframe(result['table'],hide_index=True,use_container_width=True)
                    st.caption('SHAP approximatif : contributions à la probabilité de la classe prédite, et non preuves causales. Référence issue du jeu d’entraînement.')
    else:
        st.info('Explications pré-calculées au sprint 6 sur les modèles initiaux, pas sur le CSV courant ni sur les modèles calibrés.')
        model=st.selectbox('Modèle initial',['random_forest','mlp'],format_func=lambda m:NAMES[m])
        folder=RESULTS/'shap'
        global_files=sorted(folder.glob(f'{model}*importance*.png'))
        local_files=sorted((folder/'local'/model).glob('*waterfall.png'))
        for tab,files in zip(st.tabs(['Importance globale et par classe','Explications locales']),[global_files,local_files]):
            with tab:
                if files:
                    choice=st.selectbox('Graphique',files,format_func=lambda p:p.stem,key=str(files[0]))
                    st.image(str(choice))
                else: st.warning('Graphiques SHAP introuvables.')
        for file in [folder/f'{model}_importance_globale.csv',folder/'local'/model/'rapport_local.csv']:
            if file.exists():
                with st.expander(file.stem): st.dataframe(pd.read_csv(file),use_container_width=True)
elif page=='Performances':
    heading('Performances des modèles','Comparaison des configurations initiales et calibrées.')
    view=st.radio('Type de résultats',['Analyse courante','Évaluations historiques'],horizontal=True,key='performance_view')
    if view=='Analyse courante':
        if not analysis: st.info('Aucune analyse effectuée. Lancez une analyse réseau.')
        else:
            context()
            evaluation(analysis[1])
    else:
        folder=RESULTS/'calibration'; csv=folder/'comparaison_finale.csv'
        if csv.exists():
            df=pd.read_csv(csv)
            if {'ensemble','modele','methode','accuracy','macro_f1','fpr','fnr','ece'}.issubset(df.columns):
                test=df[df.ensemble=='test'].copy(); test['configuration']=test.modele+' / '+test.methode
                metric=st.selectbox('Indicateur',['accuracy','macro_f1','fpr','fnr','ece','brier','log_loss'] if {'brier','log_loss'}.issubset(test.columns) else ['accuracy','macro_f1','fpr','fnr','ece'])
                chart(px.bar(test,x='configuration',y=metric,color='configuration'))
            st.dataframe(df,use_container_width=True,hide_index=True)
        else: st.warning('Comparaison du sprint 6 introuvable.')
        st.subheader('Courbes de fiabilité')
        for col,model in zip(st.columns(2),['random_forest','mlp']):
            with col:
                img=folder/f'{model}_fiabilite.png'
                if img.exists(): st.image(str(img))
        st.caption('Résultats historiques : validation et test déjà consultés. La calibration réduit les fausses alertes mais augmente les attaques manquées.')
else:
    heading('Schéma des données','Structure des entrées attendues par les modèles.')
    st.metric('Caractéristiques attendues',schema['nombre_features'])
    features=pd.DataFrame({'feature':schema['features'],'type':['catégorielle' if c in schema['colonnes_categorielles'] else 'numérique' for c in schema['features']]})
    search=st.text_input('Rechercher une caractéristique')
    st.dataframe(features[features.feature.str.contains(search,case=False,regex=False)],use_container_width=True,hide_index=True)
