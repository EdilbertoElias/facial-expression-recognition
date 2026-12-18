import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import cv2
from sklearn.metrics import confusion_matrix

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"     # esconde avisos informativos
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"    # esconde o aviso do oneDNN

df = pd.read_csv("data/fer2013.csv")

# transforma cada texto "70 80 82 ..." numa tabela 48x48
x = np.array([np.array(p.split(), dtype=np.uint8) for p in df.pixels]).reshape(-1, 48, 48)
y = df.emotion.values

treino    = df.Usage == "Training"
validacao = df.Usage == "PublicTest"
teste     = df.Usage == "PrivateTest"

# plt.imshow(x[0], cmap="gray"); 
# plt.title(y[0]); 
# plt.show()

model = tf.keras.models.load_model("models/fer2013_mini_XCEPTION.102-0.66.hdf5", compile=False)
print(model.input_shape)   # deve mostrar (None, 64, 64, 1)

# prepara as fotos de teste do jeito que a CNN espera: 64x64, escala [-1, 1]
X64 = np.array([cv2.resize(img, (64, 64)) for img in x[teste]])
x = ((X64 / 255.0 - 0.5) * 2.0).reshape(-1, 64, 64, 1).astype("float32")

pred = model.predict(x, batch_size=256, verbose=0).argmax(axis=1)  # emoção com maior %
print("acurácia teste:", (pred == y[teste]).mean())                # deve dar ~0.65
print(confusion_matrix(y[teste], pred))