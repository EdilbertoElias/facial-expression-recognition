#!/usr/bin/env bash
# Roda o projeto inteiro em ordem: treino -> benchmark -> interface.
# Uso (Git Bash, na pasta do projeto):  ./run_all.sh
set -e   # se um passo falhar, para tudo (não segue com modelo quebrado)

# usa o Python do venv (Windows: .venv/Scripts, Linux/Mac: .venv/bin)
if [ -f .venv/Scripts/python ]; then PY=.venv/Scripts/python; else PY=.venv/bin/python; fi

# 1) treino: só se os modelos ainda não existem (demora alguns minutos)
if [ ! -f models/lbp_knn.joblib ] || [ ! -f models/hog_svm.joblib ]; then
    echo "== Treinando LBP+KNN e HOG+SVM =="
    "$PY" train_classic.py
else
    echo "== Modelos já existem, pulando treino (apague models/*.joblib para treinar de novo) =="
fi

# 2) benchmark: gera results.csv e results.md
echo "== Benchmark =="
"$PY" benchmark.py

# 3) interface
echo "== Abrindo a interface =="
"$PY" app.py
