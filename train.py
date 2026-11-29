from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from detector import FEATURE_NAMES, extract_features
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
ARTIFACT=ROOT/'artifacts'/'detector.joblib'
EXTENSIONS={'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}
def load_dataset(data_dir):
    X=[]; y=[]; groups=[]; sources=[]
    for label, name in enumerate(('real','synthetic')):
        class_dir=data_dir/name
        for path in sorted(p for p in class_dir.rglob('*') if p.suffix.lower() in EXTENSIONS):
            try:
                with Image.open(path) as im: X.append(extract_features(im))
                y.append(label)
                rel=path.parent.relative_to(class_dir)
                groups.append(rel.parts[0] if rel.parts else path.stem)
                sources.append(str(path.relative_to(data_dir)))
            except (OSError,UnidentifiedImageError,ValueError) as exc: print(f'Skipping {path}: {exc}')
    if not X: raise SystemExit(f'No readable images in {data_dir}/real or {data_dir}/synthetic')
    return np.stack(X),np.asarray(y,dtype=np.int64),np.asarray(groups),sources
def train(data_dir=DATA,output=ARTIFACT,seed=42,group_split=False):
    X,y,groups,sources=load_dataset(data_dir); counts=np.bincount(y,minlength=2)
    if min(counts)<8: raise SystemExit(f'Need 8+ images per class; found real={counts[0]}, synthetic={counts[1]}.')
    if group_split:
        train_idx=[]; test_idx=[]
        for label in (0,1):
            idx=np.flatnonzero(y==label)
            if len(np.unique(groups[idx]))<2: raise SystemExit('Group split needs at least two source subfolders per class.')
            a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(X[idx],y[idx],groups[idx]))
            train_idx.extend(idx[a]); test_idx.extend(idx[b])
        train_idx=np.asarray(train_idx); test_idx=np.asarray(test_idx)
        X_train,X_test,y_train,y_test=X[train_idx],X[test_idx],y[train_idx],y[test_idx]
    else:
        X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,stratify=y,random_state=seed)
        train_idx=test_idx=None
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced'))
    model.fit(X_train,y_train); scores=model.predict_proba(X_test)[:,1]; pred=(scores>=.5).astype(int)
    output.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({'model':model,'feature_names':FEATURE_NAMES,'classes':['real','synthetic'],'seed':seed,
        'split':'group' if group_split else 'random',
        'train_sources':[sources[i] for i in train_idx] if group_split else [],
        'test_sources':[sources[i] for i in test_idx] if group_split else []},output)
    print(f'Saved model: {output}\nImages: real={counts[0]}, synthetic={counts[1]} | train={len(y_train)}, test={len(y_test)}')
    print(f'Holdout accuracy: {accuracy_score(y_test,pred):.3f}\nHoldout ROC AUC: {roc_auc_score(y_test,scores):.3f}')
    print('Confusion matrix (true rows, predicted columns; real, synthetic):'); print(confusion_matrix(y_test,pred))
    print(classification_report(y_test,pred,target_names=['real','synthetic'],zero_division=0))
    print('Random image splits may overstate generalization when sources overlap.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Train a synthetic-image baseline')
    p.add_argument('--data',type=Path,default=DATA); p.add_argument('--output',type=Path,default=ARTIFACT)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--group-split',action='store_true',help='Keep nested source folders together')
    a=p.parse_args(); train(a.data,a.output,a.seed,a.group_split)
