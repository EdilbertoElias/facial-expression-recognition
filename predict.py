import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import time, cv2, joblib, numpy as np
import tensorflow as tf

from features import lbp_features, hog_features

EMOCOES = ["Raiva", "Nojo", "Medo", "Feliz", "Triste", "Surpresa", "Neutro"]

# carrega os modelos UMA vez só (quando o arquivo é importado)
knn = joblib.load("models/lbp_knn.joblib")
svm = joblib.load("models/hog_svm.joblib")
cnn = tf.keras.models.load_model("models/fer2013_mini_XCEPTION.102-0.66.hdf5", compile=False)
cnn_fast =  tf.function(lambda x, training=False: cnn(x, training=training))  # versão compilada (mais rápida)

def rodar(nome, func):
    t0 = time.perf_counter()               # liga o cronômetro
    probs = func()
    ms = (time.perf_counter() - t0) * 1000 # desliga e converte para ms
    i = int(np.argmax(probs))              # emoção com maior porcentagem
    return nome, EMOCOES[i], float(probs[i]), ms

def cnn_probs(rosto):
    r64 = cv2.resize(rosto, (64, 64))
    x = ((r64 / 255.0 - 0.5) * 2.0).reshape(1, 64, 64, 1).astype("float32")
    return cnn_fast([x], training=False).numpy()[0]   # chamar o modelo direto (ver abaixo)

def predict_all(rosto):                    # rosto em tons de cinza, qualquer tamanho
    return [
        rodar("LBP + KNN",     lambda: knn.predict_proba([lbp_features(cv2.resize(rosto, (48, 48)))])[0]),
        rodar("HOG + SVM",     lambda: svm.predict_proba([hog_features(cv2.resize(rosto, (48, 48)))])[0]),
        rodar("mini-Xception", lambda: cnn_probs(rosto)),
    ]

predict_all(np.zeros((48, 48), np.uint8))  # aquecimento (o "café da cafeteira")

if __name__ == "__main__":
    import pandas as pd
    df = pd.read_csv("data/fer2013.csv")
    df = df[df.Usage == "PrivateTest"]
    rosto = np.array(df.pixels.iloc[0].split(), dtype=np.uint8).reshape(48, 48)
    print("True Emotion:", EMOCOES[df.emotion.iloc[0]])
    for nome, emo, conf, ms in predict_all(rosto):
        print(f"{nome:15s} {emo:10s} conf={conf:.0%}  {ms:.1f} ms")
