import cv2, gradio as gr
from predict import predict_all

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def analisar(img):
    if img is None:                                       # clicou sem foto
        return None, "Tire ou envie uma foto primeiro.", "", ""
    cinza = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    rostos = detector.detectMultiScale(cinza, scaleFactor=1.1, minNeighbors=5)
    if len(rostos) == 0:
        return img, "Nenhum rosto detectado", "", ""
    x, y, w, h = max(rostos, key=lambda r: r[2] * r[3])   # maior rosto
    m = int(0.15 * w)                                     # folga
    recorte = cinza[max(0, y-m):y+h+m, max(0, x-m):x+w+m]
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    textos = [f"### {nome}\n**{emo}**\n\nconfiança: {conf:.0%}\n\n{ms:.1f} ms"
              for nome, emo, conf, ms in predict_all(recorte)]
    return img, *textos

with gr.Blocks() as demo:
    entrada = gr.Image(sources=["webcam", "upload"], type="numpy")
    botao = gr.Button("Analisar")
    saida_img = gr.Image()
    with gr.Row():                                        # 3 colunas lado a lado
        c1, c2, c3 = gr.Markdown(), gr.Markdown(), gr.Markdown()
    botao.click(analisar, entrada, [saida_img, c1, c2, c3])

demo.launch()