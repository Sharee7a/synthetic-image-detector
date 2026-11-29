from pathlib import Path
import argparse
import joblib
from PIL import Image
from detector import extract_features
from train import ARTIFACT
def predict(image_path,model_path=ARTIFACT):
    bundle=joblib.load(model_path)
    with Image.open(image_path) as im: x=extract_features(im).reshape(1,-1)
    score=float(bundle['model'].predict_proba(x)[0,1])
    return {'label':'synthetic-like' if score>=.5 else 'real-like','synthetic_score':score,'model_split':bundle.get('split','unknown')}
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Score one image with a trained detector'); p.add_argument('image',type=Path); p.add_argument('--model',type=Path,default=ARTIFACT); a=p.parse_args()
    if not a.model.exists(): raise SystemExit(f'Model not found: {a.model}. Train first with python train.py')
    r=predict(a.image,a.model); print(f"Prediction: {r['label']}\nSynthetic score: {r['synthetic_score']:.1%}\nTraining split: {r['model_split']}\nThis score is not proof of origin.")
