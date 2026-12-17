import joblib
from src.data import FEATURES, TARGET, load_dataset
from src.train import build_candidates
from src.predict import predict

def test_dataset_contract():
    df=load_dataset("data/loan_applications.csv")
    assert set(FEATURES+[TARGET]).issubset(df.columns)
    assert set(df[TARGET].unique())=={0,1}
    assert 0.02 < df[TARGET].mean() < 0.50

def test_models_fit_and_return_probabilities():
    df=load_dataset("data/loan_applications.csv")
    for model in build_candidates().values():
        model.fit(df[FEATURES].iloc[:500],df[TARGET].iloc[:500])
        p=model.predict_proba(df[FEATURES].iloc[500:515])[:,1]
        assert len(p)==15 and ((p>=0)&(p<=1)).all()

def test_batch_prediction(tmp_path):
    df=load_dataset("data/loan_applications.csv"); model=build_candidates()["logistic_regression"]
    model.fit(df[FEATURES],df[TARGET])
    path=tmp_path/"m.joblib"; joblib.dump({"model":model,"threshold":.5},path)
    out=tmp_path/"predictions.csv"; result=predict("data/sample_applications.csv",out,path)
    assert out.exists() and len(result)==10
    assert {"default_probability","predicted_default"}.issubset(result.columns)
