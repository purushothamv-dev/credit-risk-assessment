import argparse, json
from pathlib import Path
import joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data import FEATURES, TARGET, NUMERIC_FEATURES, CATEGORICAL_FEATURES, load_dataset

ROOT=Path(__file__).resolve().parents[1]

def make_pipeline(estimator):
    numeric=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())])
    categorical=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))])
    prep=ColumnTransformer([("numeric",numeric,NUMERIC_FEATURES),("categorical",categorical,CATEGORICAL_FEATURES)])
    return Pipeline([("preprocess",prep),("classifier",estimator)])

def build_candidates():
    return {
      "logistic_regression":make_pipeline(LogisticRegression(max_iter=1500,class_weight="balanced",random_state=42)),
      "random_forest":make_pipeline(RandomForestClassifier(n_estimators=200,min_samples_leaf=3,class_weight="balanced_subsample",random_state=42,n_jobs=-1))
    }

def train(data_path=None,output_dir=None):
    data_path=Path(data_path or ROOT/"data"/"loan_applications.csv")
    out=Path(output_dir or ROOT); (out/"models").mkdir(parents=True,exist_ok=True); (out/"reports").mkdir(parents=True,exist_ok=True)
    df=load_dataset(data_path); X,y=df[FEATURES],df[TARGET].astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    results={}; rows=[]
    for name,model in build_candidates().items():
        model.fit(Xtr,ytr); prob=model.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
        m={"model":name,"accuracy":accuracy_score(yte,pred),"precision":precision_score(yte,pred,zero_division=0),"recall":recall_score(yte,pred,zero_division=0),"f1":f1_score(yte,pred,zero_division=0),"roc_auc":roc_auc_score(yte,prob),"average_precision":average_precision_score(yte,prob)}
        rows.append(m); results[name]=(model,prob,pred)
    comparison=pd.DataFrame(rows).sort_values("average_precision",ascending=False)
    comparison.to_csv(out/"reports"/"model_comparison.csv",index=False)
    name=str(comparison.iloc[0]["model"]); model,prob,pred=results[name]
    metrics={"selected_model":name,"selection_metric":"average_precision","threshold":.5,"test_rows":len(yte),"test_default_rate":float(yte.mean()),"metrics":{"accuracy":float(accuracy_score(yte,pred)),"precision":float(precision_score(yte,pred,zero_division=0)),"recall":float(recall_score(yte,pred,zero_division=0)),"f1":float(f1_score(yte,pred,zero_division=0)),"roc_auc":float(roc_auc_score(yte,prob)),"average_precision":float(average_precision_score(yte,prob)),"confusion_matrix":confusion_matrix(yte,pred).tolist(),"classification_report":classification_report(yte,pred,output_dict=True,zero_division=0)}}
    joblib.dump({"model":model,"threshold":.5,"model_name":name},out/"models"/"credit_risk_model.joblib")
    (out/"reports"/"best_model_metrics.json").write_text(json.dumps(metrics,indent=2))
    return comparison,metrics

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",default=str(ROOT/"data"/"loan_applications.csv")); p.add_argument("--output-dir",default=str(ROOT)); a=p.parse_args()
    comp,metrics=train(a.data,a.output_dir); print(comp.to_string(index=False)); print(json.dumps({k:v for k,v in metrics.items() if k!="metrics"},indent=2)); print(json.dumps(metrics["metrics"],indent=2))
if __name__=="__main__": main()
