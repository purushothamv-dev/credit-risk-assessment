import argparse
from pathlib import Path
import joblib, pandas as pd
from .data import FEATURES
ROOT=Path(__file__).resolve().parents[1]
def predict(input_path,output_path,model_path=None,threshold=None):
    bundle=joblib.load(model_path or ROOT/"models"/"credit_risk_model.joblib")
    cutoff=bundle["threshold"] if threshold is None else threshold
    if not 0<cutoff<1: raise ValueError("threshold must be between 0 and 1")
    df=pd.read_csv(input_path); missing=set(FEATURES)-set(df.columns)
    if missing: raise ValueError(f"Missing features: {sorted(missing)}")
    prob=bundle["model"].predict_proba(df[FEATURES])[:,1]
    result=df.copy(); result["default_probability"]=prob; result["predicted_default"]=(prob>=cutoff).astype(int)
    Path(output_path).parent.mkdir(parents=True,exist_ok=True); result.to_csv(output_path,index=False)
    return result
def main():
    p=argparse.ArgumentParser(); p.add_argument("--input",required=True); p.add_argument("--output",required=True); p.add_argument("--model",default=str(ROOT/"models"/"credit_risk_model.joblib")); p.add_argument("--threshold",type=float); a=p.parse_args()
    result=predict(a.input,a.output,a.model,a.threshold); print(f"Scored {len(result)} applications -> {a.output}"); print(result[["default_probability","predicted_default"]].to_string(index=False))
if __name__=="__main__": main()
