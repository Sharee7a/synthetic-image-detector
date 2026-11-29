from pathlib import Path
import argparse,json
import joblib,numpy as np
from PIL import Image,UnidentifiedImageError
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,roc_auc_score
from detector import extract_features
from train import ARTIFACT,EXTENSIONS
def evaluate(model_path,data_dir):
    bundle=joblib.load(model_path); X=[]; y=[]
    for label,name in enumerate(('real','synthetic')):
        for path in sorted(p for p in (data_dir/name).rglob('*') if p.suffix.lower() in EXTENSIONS):
            try:
                with Image.open(path) as im: X.append(extract_features(im))
                y.append(label)
            except (OSError,UnidentifiedImageError,ValueError) as exc: print(f'Skipping {path}: {exc}')
    if not X or len(set(y))!=2: raise SystemExit('Need readable images in both real/ and synthetic/ evaluation folders.')
    scores=bundle['model'].predict_proba(np.stack(X))[:,1]; pred=(scores>=.5).astype(int)
    report={'images':len(y),'accuracy':float(accuracy_score(y,pred)),'roc_auc':float(roc_auc_score(y,scores)),
      'confusion_matrix_rows_true_real_synthetic':confusion_matrix(y,pred).tolist(),
      'classification_report':classification_report(y,pred,target_names=['real','synthetic'],output_dict=True,zero_division=0),
      'model_training_split':bundle.get('split','unknown'),'warning':'Result only applies to this evaluation set; source/generator separation matters.'}
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Evaluate on a separate labeled image set'); p.add_argument('--model',type=Path,default=ARTIFACT); p.add_argument('--data',type=Path,required=True); a=p.parse_args(); evaluate(a.model,a.data)
