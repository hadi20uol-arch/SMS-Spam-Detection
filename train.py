"""Reproducible SMS spam training, evaluation and artifact generation."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve, make_scorer)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from spam_core import ROOT, normalize_text, preprocess
SEED = 42
LABELS = ['ham', 'spam']

def read_dataset(path):
    """Rejoin spillover fields and remove ambiguous/duplicate texts."""
    raw = pd.read_csv(path, encoding='latin-1', dtype=str, keep_default_na=False)
    if not {'v1', 'v2'}.issubset(raw.columns):
        raise ValueError('Expected CSV with v1 and v2 columns.')
    overflow = [c for c in raw.columns if c.startswith('Unnamed:')]
    texts = raw[['v2'] + overflow].apply(lambda r: ','.join(v for v in r if v.strip()), axis=1)
    data = pd.DataFrame({'source_row': np.arange(2, len(raw)+2), 'label': raw.v1.str.strip().str.lower(), 'message': texts})
    data['key'] = data.message.map(normalize_text)
    valid = data.label.isin(LABELS) & data.key.ne('')
    cleaned = data.loc[valid].copy()
    conflicts = cleaned.groupby('key').label.nunique()
    ambiguous = conflicts[conflicts > 1].index
    conflict_count = int(cleaned.key.isin(ambiguous).sum())
    cleaned = cleaned.loc[~cleaned.key.isin(ambiguous)]
    duplicates = int(cleaned.duplicated('key').sum())
    cleaned = cleaned.drop_duplicates('key').reset_index(drop=True)
    stats = {'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'raw_rows':len(raw),
             'raw_counts':{k:int(v) for k,v in raw.v1.value_counts().items()},
             'overflow_rows':int(raw[overflow].ne('').any(axis=1).sum()) if overflow else 0,
             'invalid_rows':int((~valid).sum()),'conflicting_rows_removed':conflict_count,
             'duplicates_removed':duplicates,'clean_rows':len(cleaned),
             'clean_counts':{k:int(v) for k,v in cleaned.label.value_counts().items()}}
    return cleaned, stats

def vectorizer(kind='tfidf'):
    cls = TfidfVectorizer if kind == 'tfidf' else CountVectorizer
    # Keep short words, negation and stopwords: useful in SMS.
    return cls(preprocessor=preprocess, lowercase=False, token_pattern=r'(?u)\b\w+\b',
               min_df=2, ngram_range=(1,2), max_features=20000)

def candidates():
  # Model selection (Zaid): every candidate is tuned with 3-fold stratified
    # GridSearchCV on training data only; the highest mean spam F1 wins.
    """Small hyperparameter grids; features are fitted on training folds only."""
    def pipe(model, kind='tfidf'):
        return Pipeline([('features',vectorizer(kind)),('classifier',model)])
    return {
        'Majority baseline': (pipe(DummyClassifier(strategy='most_frequent')), {}),
        'Count + Naive Bayes': (pipe(MultinomialNB(), 'count'), {'classifier__alpha':[0.1,0.5,1.0], 'features__ngram_range':[(1,1),(1,2)]}),
        'TF-IDF + Naive Bayes': (pipe(MultinomialNB()), {'classifier__alpha':[0.1,0.5,1.0], 'features__ngram_range':[(1,1),(1,2)]}),
        'Logistic regression': (pipe(LogisticRegression(max_iter=2000,class_weight='balanced',random_state=SEED)), {'classifier__C':[0.5,2,5]}),
        'Linear SVM': (pipe(LinearSVC(class_weight='balanced',random_state=SEED,max_iter=10000)), {'classifier__C':[0.25,1,4]}),
        'Random forest': (pipe(RandomForestClassifier(n_estimators=60,class_weight='balanced_subsample',random_state=SEED,n_jobs=1)), {'classifier__max_depth':[None,40]})}

def scores(model, x):
    if hasattr(model,'predict_proba'):
        return model.predict_proba(x)[:,list(model.classes_).index('spam')]
    return model.decision_function(x)

def evaluate(model, x, y):
    pred = model.predict(x); s = scores(model,x)
    return {'accuracy':float(accuracy_score(y,pred)), 'precision':float(precision_score(y,pred,pos_label='spam',zero_division=0)),
            'recall':float(recall_score(y,pred,pos_label='spam',zero_division=0)), 'f1':float(f1_score(y,pred,pos_label='spam',zero_division=0)),
            'roc_auc':float(roc_auc_score(y=='spam',s)), 'average_precision':float(average_precision_score(y=='spam',s)),
            'confusion_matrix':confusion_matrix(y,pred,labels=LABELS).tolist()}, pred, s

def save_charts(data, result, curves, output):
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(output/name,dpi=150,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.8,3.8)); counts=data.label.value_counts().reindex(LABELS)
    bars=ax.bar(counts.index,counts.values,color=['#167d82','#e48e45']); ax.bar_label(bars,padding=3); ax.set_ylim(0,max(counts)*1.15); ax.set_ylabel('Messages'); ax.set_title('Cleaned dataset: label distribution'); save(fig,'distribution.png')
    fig,ax=plt.subplots(figsize=(6.8,3.8)); bins=np.arange(0,501,20)
    for label,color in [('ham','#167d82'),('spam','#e48e45')]:
        ax.hist(data.loc[data.label==label,'message'].str.len().clip(upper=499),bins=bins,density=True,alpha=.55,label=label,color=color)
    ax.set_xlabel('Characters (500+ grouped at right)'); ax.set_ylabel('Density'); ax.set_title('Message length by class'); ax.legend(); save(fig,'lengths.png')
    models=result['models']; names=list(models); y=np.arange(len(names)); fig,ax=plt.subplots(figsize=(8.8,4.6)); ax.barh(y-.17,[models[n]['cv_f1'] for n in names],.32,label='CV F1',color='#167d82'); ax.barh(y+.17,[models[n]['f1'] for n in names],.32,label='Test F1',color='#e48e45'); ax.set_yticks(y,names); ax.invert_yaxis(); ax.set_xlim(0,1.03); ax.set_xlabel('Spam F1'); ax.legend(loc='lower right'); ax.set_title('Model comparison (selection by CV only)'); save(fig,'comparison.png')
    cm=np.array(models[result['selected_model']]['confusion_matrix']); fig,ax=plt.subplots(figsize=(4.8,4)); ax.imshow(cm,cmap='Blues'); ax.set_xticks([0,1],LABELS); ax.set_yticks([0,1],LABELS); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title('Selected model: test confusion matrix')
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else '#111827',fontsize=18)
    save(fig,'confusion.png')
    fig,ax=plt.subplots(figsize=(6.8,4.5))
    for name,(truth,score) in curves.items():
        fpr,tpr,_=roc_curve(truth,score); ax.plot(fpr,tpr,label=f'{name} ({models[name]["roc_auc"]:.3f})')
    ax.plot([0,1],[0,1],'k--',alpha=.4); ax.set(xlabel='False positive rate',ylabel='True positive rate',title='ROC curves (held-out test)'); ax.legend(fontsize=8,loc='lower right'); save(fig,'roc.png')
    fig,ax=plt.subplots(figsize=(6.8,4.5))
    for name,(truth,score) in curves.items():
        p,r,_=precision_recall_curve(truth,score); ax.plot(r,p,label=f'{name} ({models[name]["average_precision"]:.3f})')
    ax.set(xlabel='Spam recall',ylabel='Spam precision',title='Precision-recall curves (held-out test)'); ax.legend(fontsize=8,loc='lower left'); save(fig,'pr.png')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data'/'spam.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--test-size',type=float,default=.2)
    parser.add_argument('--folds',type=int,default=3)
    args=parser.parse_args(); output=args.output; output.mkdir(parents=True,exist_ok=True)
    data,stats=read_dataset(args.data)
    train,test=train_test_split(data,test_size=args.test_size,random_state=SEED,stratify=data.label)
    assert not set(train.key)&set(test.key), 'Duplicate text leakage'
    xtr,ytr=train.message,train.label; xte,yte=test.message,test.label
    cv=StratifiedKFold(n_splits=args.folds,shuffle=True,random_state=SEED)
    scorer=make_scorer(f1_score,pos_label='spam',zero_division=0)
    trained={}; models={}
    for name,(pipe,grid) in candidates().items():
        started=time.perf_counter(); search=GridSearchCV(pipe,grid,cv=cv,scoring=scorer,n_jobs=1,refit=True,error_score='raise')
        search.fit(xtr,ytr); trained[name]=search.best_estimator_
        models[name]={'cv_f1':float(search.best_score_), 'cv_std':float(search.cv_results_['std_test_score'][search.best_index_]),'params':search.best_params_,'training_seconds':round(time.perf_counter()-started,3)}
        print(name, 'CV F1:',round(search.best_score_,4),flush=True)
    # Lock selection before computing held-out test metrics.
    winner=max(models,key=lambda name:models[name]['cv_f1']); print('Selected before test:',winner,flush=True)
    curves={}; selected_pred=None
    for name,model in trained.items():
        metrics,pred,score=evaluate(model,xte,yte); models[name].update(metrics); curves[name]=(yte=='spam',score)
        if name==winner: selected_pred=pred
    result={'dataset':stats,'split':{'seed':SEED,'train_rows':len(train),'test_rows':len(test),'train_counts':{k:int(v) for k,v in ytr.value_counts().items()},'test_counts':{k:int(v) for k,v in yte.value_counts().items()},'test_size':args.test_size,'folds':args.folds},'selection_metric':'mean stratified CV spam F1','selected_model':winner,'models':models,'versions':{'scikit_learn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__}}
    (output/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    joblib.dump(trained[winner],output/'model.joblib',compress=3)
    # Error analysis records logical CSV record numbers (1-based incl. header), not SMS text.
    errors=test[['source_row','label']].copy(); errors['predicted']=selected_pred; errors['characters']=test.message.str.len(); errors=errors.loc[errors.label!=errors.predicted]; errors.to_csv(output/'errors.csv',index=False)
    pd.DataFrame([{k:v for k,v in m.items() if k not in ('params','confusion_matrix')}|{'model':n} for n,m in models.items()]).to_csv(output/'model_comparison.csv',index=False)
    save_charts(data,result,curves,output)
    print('Saved results to',output)

if __name__=='__main__': main()
