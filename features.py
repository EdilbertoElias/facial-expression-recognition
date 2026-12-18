import numpy as np
from skimage.feature import local_binary_pattern, hog

def lbp_features(img):                       # img: 48x48, valores 0-255
    lbp = local_binary_pattern(img, P=8, R=1, method="default")  # calcula o LBP de cada pixel, devolvendo uma tabela 48x48 com valores 0-255
    feats = []
    for i in range(4):                       # grade 4x4 = 16 quadrados
        for j in range(4):
            bloco = lbp[i*12:(i+1)*12, j*12:(j+1)*12]
            hist, _ = np.histogram(bloco, bins=256, range=(0, 256))
            feats.append(hist / hist.sum())  # vira proporção (soma = 1)
    return np.concatenate(feats)             # 16 x 256 = 4096 números

def hog_features(img):
    return hog(img, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")
