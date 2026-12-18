from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import joblib
import numpy as np, pandas as pd

from features import lbp_features, hog_features

df = pd.read_csv("data/fer2013.csv")

X = np.array([np.array(p.split(), dtype=np.uint8) for p in df.pixels]).reshape(-1, 48, 48)
y = df.emotion.values

treino    = (df.Usage == "Training").values
validacao = (df.Usage == "PublicTest").values
teste     = (df.Usage == "PrivateTest").values

# calcula as features de todas as fotos (demora alguns minutos)
F_lbp = np.array([lbp_features(img) for img in X])
F_hog = np.array([hog_features(img) for img in X])

# --- Modelo 1: LBP + KNN, escolhendo o melhor k na validação ---
melhor_knn, melhor_nota = None, 0
for k in [3, 5, 7, 9, 15]:
    m = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)   # n_jobs=-1: usa todos os núcleos
    m.fit(F_lbp[treino], y[treino])
    nota = m.score(F_lbp[validacao], y[validacao])
    print("k =", k, "acurácia validação =", nota)
    if nota > melhor_nota:
        melhor_knn, melhor_nota = m, nota
joblib.dump(melhor_knn, "models/lbp_knn.joblib")

# --- Modelo 2: HOG + SVM calibrado, escolhendo o melhor C ---
melhor_svm, melhor_nota = None, 0
for C in [0.01, 0.1, 1]:
    svm = CalibratedClassifierCV(LinearSVC(C=C, dual=False, max_iter=2000), cv=3)
    m = make_pipeline(StandardScaler(), svm)
    m.fit(F_hog[treino], y[treino])
    nota = m.score(F_hog[validacao], y[validacao])
    print("C =", C, "acurácia validação =", nota)
    if nota > melhor_nota:
        melhor_svm, melhor_nota = m, nota
joblib.dump(melhor_svm, "models/hog_svm.joblib")

print("TESTE: LBP + KNN =", melhor_knn.score(F_lbp[teste], y[teste]))
print("TESTE: HOG + SVM =", melhor_svm.score(F_hog[teste], y[teste]))
