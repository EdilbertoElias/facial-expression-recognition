import numpy as np, pandas as pd
from predict import predict_all, EMOCOES   # carrega os 3 modelos (já aquecidos)

N_FOTOS = 50
REPETICOES = 5   # cada foto é medida várias vezes para o tempo ficar estável

# 50 fotos do teste, sempre as mesmas (random_state fixo)
df = pd.read_csv("data/fer2013.csv")
df = df[df.Usage == "PrivateTest"].sample(N_FOTOS, random_state=0)
fotos = [np.array(p.split(), dtype=np.uint8).reshape(48, 48) for p in df.pixels]
verdade = [EMOCOES[e] for e in df.emotion]

# roda tudo e guarda tempos (todas as repetições) e acertos (1 por foto)
tempos, acertos = {}, {}
for n, (foto, certo) in enumerate(zip(fotos, verdade), 1):
    for r in range(REPETICOES):
        for nome, emo, conf, ms in predict_all(foto):
            tempos.setdefault(nome, []).append(ms)
            if r == 0:
                acertos.setdefault(nome, []).append(emo == certo)
    print(f"\rfoto {n}/{N_FOTOS}", end="")
print()

# tabela final
linhas = []
for nome in tempos:
    linhas.append({
        "Modelo": nome,
        "Latência média (ms)": round(np.mean(tempos[nome]), 2),
        "Mediana (ms)": round(np.median(tempos[nome]), 2),
        f"Acurácia ({N_FOTOS} fotos)": f"{np.mean(acertos[nome]):.0%}",
    })
tabela = pd.DataFrame(linhas)
print(tabela.to_string(index=False))

# salva em CSV e em Markdown (para colar no README)
tabela.to_csv("results.csv", index=False)
with open("results.md", "w", encoding="utf-8") as f:
    f.write("| " + " | ".join(tabela.columns) + " |\n")
    f.write("|" + "---|" * len(tabela.columns) + "\n")
    for _, linha in tabela.iterrows():
        f.write("| " + " | ".join(str(v) for v in linha) + " |\n")
print("Salvo em results.csv e results.md")
