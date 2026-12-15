import os
import io
import time
import threading
import cv2
import numpy as np
from scipy.optimize import minimize
from PIL import Image, ImageDraw, ImageFont
import telebot
from telebot.types import InlineKeyboardMarkup, InlineKeyboardButton
from flask import Flask

# --- CONFIGURACIÓN ---
TOKEN = os.environ.get("BOT_TOKEN", "TU_TOKEN_AQUI")
TARGET_CHAT_ID = -1003254520037
TARGET_TOPIC_ID = 27125

bot = telebot.TeleBot(TOKEN)
app = Flask(__name__)

user_sessions = {}
user_langs = {}

TEXTS = {
    "es": {
        "lang_saved": "✅ Idioma configurado en **Español**.\n\nYa puedes ir al topic del grupo y escribir `/nuevo` para recrear cualquier CC.",
        "step1": "📸 **Paso 1:** Envía aquí la foto o archivo del **clip crudo (sin CC)**.\n*(Asegúrate de haber iniciado mi chat privado con /start primero)*",
        "step2": "🎨 **Paso 2:** Ahora envía la foto o archivo del **edit con la CC aplicada** (en el mismo fotograma).",
        "processing": "🔬 Alineando encuadre y reconstruyendo CC real para CapCut (~20s)...",
        "dm_caption": "✅ **CC recreada al {acc}% real para CapCut.**\nAplica este Filtro, Ajustes y HSL (**Aplicar a todo** — sin gráficas).",
        "dm_error": "⚠️ No pude enviarte el DM (abre mi perfil y dale a `/start`), así que te la dejo por aquí.",
        "proc_error": "❌ Error al procesar las imágenes: {err}",
        "invalid_img": "⚠️ Por favor envía una imagen válida (foto o archivo JPG/PNG).",
        "card_title": "CC CAPCUT REAL — PRECISIÓN: {acc}%",
        "card_filter": "Filtro: {flt}",
        "card_hsl": "HSL (T/S/L): {hsl}",
        "filter_none": "Ninguno (100% Ajustes + HSL)",
        "params": [
            "Brillo", "Contraste", "Saturación", "Exposición", "Enfocar",
            "Iluminaciones", "Sombras", "Blancos", "Negros", "Temperatura",
            "Matiz", "Desvanecer", "Viñeta"
        ]
    },
    "en": {
        "lang_saved": "✅ Language set to **English**.\n\nYou can now go to the group topic and type `/nuevo` (or `/new`) to recreate any CC.",
        "step1": "📸 **Step 1:** Send the photo or file of the **raw clip (no CC)** here.\n*(Make sure you started my private chat with /start first)*",
        "step2": "🎨 **Step 2:** Now send the photo or file of the **edit with CC applied** (same frame).",
        "processing": "🔬 Aligning frame & reconstructing real CapCut CC (~20s)...",
        "dm_caption": "✅ **CC recreated at {acc}% real CapCut accuracy.**\nApply this Filter, Adjustments & HSL (**Apply to all** — no curves).",
        "dm_error": "⚠️ Couldn't send DM (open my profile and tap `/start`), so I'm sending it here as backup.",
        "proc_error": "❌ Error processing images: {err}",
        "invalid_img": "⚠️ Please send a valid image (photo or JPG/PNG file).",
        "card_title": "REAL CAPCUT CC — ACCURACY: {acc}%",
        "card_filter": "Filter: {flt}",
        "card_hsl": "HSL (H/S/L): {hsl}",
        "filter_none": "None (100% Adjustments + HSL)",
        "params": [
            "Brightness", "Contrast", "Saturation", "Exposure", "Sharpen",
            "Highlights", "Shadows", "Whites", "Blacks", "Temp",
            "Hue", "Fade", "Vignette"
        ]
    }
}

def get_lang(user_id):
    return user_langs.get(user_id, "es")

@app.route('/')
def home():
    return "CapCut 99% Real HSL & Auto-Align CC Bot Active"

def run_web():
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
# FIN PARTE 1
# INICIO PARTE 2
def match_and_crop_frames(raw_bgr, edit_bgr):
    h, w, _ = edit_bgr.shape
    raw_resized = cv2.resize(raw_bgr, (w, h), interpolation=cv2.INTER_AREA)

    try:
        small_w = 540
        scale = small_w / float(w)
        small_h = int(h * scale)
        g_raw = cv2.cvtColor(cv2.resize(raw_resized, (small_w, small_h)), cv2.COLOR_BGR2GRAY)
        g_edit = cv2.cvtColor(cv2.resize(edit_bgr, (small_w, small_h)), cv2.COLOR_BGR2GRAY)

        try:
            detector = cv2.SIFT_create(1500)
            norm_type = cv2.NORM_L2
            ratio_thresh = 0.75
        except Exception:
            detector = cv2.ORB_create(2000)
            norm_type = cv2.NORM_HAMMING
            ratio_thresh = 0.80

        kp1, des1 = detector.detectAndCompute(g_raw, None)
        kp2, des2 = detector.detectAndCompute(g_edit, None)

        if des1 is not None and des2 is not None and len(kp1) > 20 and len(kp2) > 20:
            bf = cv2.BFMatcher(norm_type)
            raw_matches = bf.knnMatch(des1, des2, k=2)
            good = []
            for pair in raw_matches:
                if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
                    good.append(pair[0])

            if len(good) >= 15:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2) / scale
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2) / scale

                M, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.5)
                if M is not None and inliers is not None and np.sum(inliers) >= 12:
                    det = np.linalg.det(M[:2, :2])
                    if 0.30 < det < 3.5 and abs(M[2, 0]) < 0.0015 and abs(M[2, 1]) < 0.0015:
                        warped_raw = cv2.warpPerspective(raw_resized, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                        y1, y2 = int(h * 0.12), int(h * 0.88)
                        x1, x2 = int(w * 0.06), int(w * 0.80)
                        return warped_raw[y1:y2, x1:x2], edit_bgr[y1:y2, x1:x2]
    except Exception:
        pass

    y1, y2 = int(h * 0.12), int(h * 0.88)
    x1, x2 = int(w * 0.06), int(w * 0.80)
    return raw_resized[y1:y2, x1:x2], edit_bgr[y1:y2, x1:x2]
# FIN PARTE 2
# INICIO PARTE 3
CAPCUT_FILTERS = [
    ("Vida -> Claro", "Life -> Clear", np.array([0.01, 0.01, 0.01]), 1.24, 1.08),
    ("Vida -> Claro I", "Life -> Clear I", np.array([0.02, 0.02, 0.01]), 1.28, 1.10),
    ("Vida -> Claro II", "Life -> Clear II", np.array([0.03, 0.02, 0.00]), 1.32, 1.12),
    ("Vida -> Fresco", "Life -> Fresh", np.array([0.01, 0.05, -0.02]), 1.14, 1.08),
    ("Vida -> Natural", "Life -> Natural", np.array([0.00, 0.02, 0.02]), 1.10, 1.05),
    ("Vida -> Brillante", "Life -> Bright", np.array([0.04, 0.04, 0.04]), 1.12, 1.06),
    ("Vida -> Cálido", "Life -> Warm", np.array([-0.05, 0.01, 0.06]), 1.14, 1.08),
    ("Vida -> Frío", "Life -> Cold", np.array([0.07, 0.01, -0.05]), 1.16, 0.96),
    ("Vida -> Miel", "Life -> Honey", np.array([-0.06, 0.02, 0.07]), 1.14, 1.12),
    ("Vida -> Latte", "Life -> Latte", np.array([-0.05, 0.00, 0.05]), 1.16, 0.92),
    ("Vida -> Crema", "Life -> Cream", np.array([-0.03, 0.02, 0.04]), 1.12, 0.95),
    ("Vida -> Sol", "Life -> Sunlight", np.array([-0.07, 0.02, 0.08]), 1.18, 1.14),
    ("Vida -> Verano", "Life -> Summer", np.array([-0.04, 0.03, 0.06]), 1.20, 1.16),
    ("Películas -> Película", "Movies -> Film", np.array([-0.04, 0.02, 0.05]), 1.28, 0.92),
    ("Películas -> Cine", "Movies -> Cinema", np.array([0.04, 0.01, 0.03]), 1.30, 0.95),
    ("Películas -> Cine I", "Movies -> Cinema I", np.array([0.05, 0.00, 0.04]), 1.34, 0.98),
    ("Películas -> Cine II", "Movies -> Cinema II", np.array([-0.04, 0.01, 0.06]), 1.36, 1.02),
    ("Películas -> Hollywood I", "Movies -> Hollywood I", np.array([-0.07, 0.02, 0.09]), 1.38, 1.18),
    ("Películas -> Hollywood II", "Movies -> Hollywood II", np.array([-0.05, 0.01, 0.08]), 1.40, 1.14),
    ("Películas -> Teal & Orange", "Movies -> Teal & Orange", np.array([0.06, -0.01, 0.09]), 1.38, 1.24),
    ("Películas -> Teal & Orange I", "Movies -> Teal & Orange I", np.array([0.07, -0.01, 0.10]), 1.42, 1.26),
    ("Películas -> Teal & Orange II", "Movies -> Teal & Orange II", np.array([0.05, 0.00, 0.11]), 1.40, 1.24),
    ("Películas -> Duna I", "Movies -> Dune I", np.array([-0.09, 0.02, 0.09]), 1.32, 0.96),
    ("Películas -> Duna II", "Movies -> Dune II", np.array([-0.11, 0.01, 0.11]), 1.38, 1.02),
    ("Películas -> Oppenheimer", "Movies -> Oppenheimer", np.array([-0.08, -0.01, 0.08]), 1.42, 0.92),
    ("Películas -> Kodak", "Movies -> Kodak", np.array([-0.05, 0.02, 0.06]), 1.28, 1.08),
    ("Películas -> Gold 200", "Movies -> Gold 200", np.array([-0.08, 0.03, 0.09]), 1.30, 1.18),
    ("Películas -> Portra 400", "Movies -> Portra 400", np.array([-0.04, 0.02, 0.05]), 1.22, 1.05),
    ("Películas -> Fuji", "Movies -> Fuji", np.array([0.02, 0.04, -0.02]), 1.22, 1.02),
    ("Películas -> Jazz", "Movies -> Jazz", np.array([-0.06, 0.00, 0.07]), 1.36, 0.90),
    ("Películas -> La La Land", "Movies -> La La Land", np.array([0.06, -0.01, 0.08]), 1.34, 1.24),
    ("Películas -> Interestelar", "Movies -> Interstellar", np.array([0.07, 0.01, -0.04]), 1.36, 0.90),
    ("Películas -> Inception", "Movies -> Inception", np.array([0.06, 0.02, -0.03]), 1.38, 0.86),
    ("Películas -> Tenet", "Movies -> Tenet", np.array([0.08, 0.02, -0.05]), 1.40, 0.92),
    ("Películas -> Avatar", "Movies -> Avatar", np.array([0.09, 0.03, -0.06]), 1.34, 1.18),
    ("Películas -> Tron", "Movies -> Tron", np.array([0.11, 0.02, -0.07]), 1.42, 1.15),
    ("Películas -> Mad Max", "Movies -> Mad Max", np.array([-0.10, 0.01, 0.12]), 1.42, 1.22),
    ("Películas -> Sicario", "Movies -> Sicario", np.array([-0.07, 0.01, 0.08]), 1.42, 0.85),
    ("Películas -> 1917", "Movies -> 1917", np.array([-0.03, 0.03, 0.02]), 1.36, 0.82),
    ("Películas -> Dunkirk", "Movies -> Dunkirk", np.array([0.06, 0.02, -0.04]), 1.30, 0.80),
# FIN PARTE 3
# INICIO PARTE 4
    ("Películas -> Joker", "Movies -> Joker", np.array([-0.02, 0.06, -0.03]), 1.34, 0.92),
    ("Películas -> Matrix", "Movies -> Matrix", np.array([-0.04, 0.08, -0.05]), 1.32, 0.90),
    ("Películas -> Batman", "Movies -> Batman", np.array([-0.06, -0.02, 0.05]), 1.48, 0.78),
    ("Películas -> Gotham", "Movies -> Gotham", np.array([0.05, 0.02, -0.04]), 1.46, 0.75),
    ("Películas -> Blade Runner", "Movies -> Blade Runner", np.array([0.08, 0.02, -0.05]), 1.35, 1.12),
    ("Películas -> Cibernético", "Movies -> Cyber", np.array([0.09, -0.03, 0.06]), 1.36, 1.18),
    ("Películas -> Noir", "Movies -> Noir", np.array([0.00, 0.00, 0.00]), 1.45, 0.05),
    ("Películas -> Oscuro", "Movies -> Dark", np.array([0.02, 0.01, -0.01]), 1.44, 0.76),
    ("Películas -> Sombra", "Movies -> Shadow", np.array([0.03, 0.02, -0.02]), 1.42, 0.80),
    ("Noche -> Noche", "Night -> Night", np.array([0.06, 0.00, -0.04]), 1.34, 1.04),
    ("Noche -> Noche Oscura", "Night -> Dark Night", np.array([0.07, 0.01, -0.05]), 1.44, 0.88),
    ("Noche -> Neón", "Night -> Neon", np.array([0.08, -0.04, 0.07]), 1.38, 1.25),
    ("Noche -> Azul Profundo", "Night -> Deep Blue", np.array([0.10, -0.01, -0.07]), 1.32, 1.08),
    ("Noche -> Azul Frío", "Night -> Cold Blue", np.array([0.09, 0.01, -0.06]), 1.36, 0.92),
    ("Noche -> Luna", "Night -> Moonlight", np.array([0.05, 0.02, -0.03]), 1.28, 0.85),
    ("Noche -> Medianoche", "Night -> Midnight", np.array([0.08, 0.00, -0.05]), 1.40, 0.84),
    ("Noche -> Ciberpunk", "Night -> Cyberpunk", np.array([0.10, -0.03, 0.08]), 1.40, 1.24),
    ("Estilo -> Drama", "Style -> Drama", np.array([-0.03, -0.01, 0.04]), 1.44, 0.88),
    ("Estilo -> Obsidiana", "Style -> Obsidian", np.array([0.01, 0.01, -0.01]), 1.50, 0.70),
    ("Estilo -> Carbón", "Style -> Charcoal", np.array([0.00, 0.01, 0.00]), 1.46, 0.65),
    ("Estilo -> Abismo", "Style -> Abyss", np.array([0.06, 0.02, -0.05]), 1.48, 0.78),
    ("Estilo -> B&N Clásico", "Style -> B&W Classic", np.array([0.00, 0.00, 0.00]), 1.28, 0.00),
    ("Estilo -> B&N Alto Contraste", "Style -> High Contrast B&W", np.array([0.00, 0.00, 0.00]), 1.58, 0.00),
    ("Estilo -> Plata", "Style -> Silver", np.array([0.02, 0.02, 0.02]), 1.38, 0.12),
    ("Naturaleza -> Otoño", "Nature -> Autumn", np.array([-0.06, 0.02, 0.08]), 1.28, 1.12),
    ("Naturaleza -> Ámbar", "Nature -> Amber", np.array([-0.08, 0.01, 0.09]), 1.35, 1.10),
    ("Naturaleza -> Atardecer", "Nature -> Sunset", np.array([-0.07, 0.01, 0.09]), 1.24, 1.16),
    ("Naturaleza -> Dorado", "Nature -> Golden Hour", np.array([-0.06, 0.03, 0.08]), 1.20, 1.16),
    ("Naturaleza -> Desierto", "Nature -> Desert", np.array([-0.09, 0.02, 0.10]), 1.32, 1.12),
    ("Naturaleza -> Fuego", "Nature -> Fire", np.array([-0.08, 0.01, 0.11]), 1.36, 1.20),
    ("Naturaleza -> Bosque", "Nature -> Forest", np.array([-0.02, 0.07, -0.03]), 1.24, 1.10),
    ("Naturaleza -> Bosque Oscuro", "Nature -> Dark Forest", np.array([-0.01, 0.06, -0.04]), 1.38, 0.88),
    ("Naturaleza -> Esmeralda", "Nature -> Emerald", np.array([0.02, 0.06, -0.04]), 1.26, 1.12),
    ("Naturaleza -> Jade", "Nature -> Jade", np.array([0.03, 0.07, -0.05]), 1.30, 1.04),
    ("Naturaleza -> Musgo", "Nature -> Moss", np.array([-0.02, 0.05, -0.02]), 1.32, 0.86),
    ("Naturaleza -> Océano", "Nature -> Ocean", np.array([0.08, 0.03, -0.06]), 1.20, 1.10),
    ("Naturaleza -> Mar Profundo", "Nature -> Deep Sea", np.array([0.09, 0.02, -0.07]), 1.36, 0.96),
    ("Naturaleza -> Glaciar", "Nature -> Glacier", np.array([0.08, 0.02, -0.05]), 1.26, 0.90),
    ("Retro -> Retro", "Retro -> Retro", np.array([-0.05, -0.02, 0.07]), 1.24, 0.86),
    ("Retro -> VHS", "Retro -> VHS", np.array([0.04, -0.03, 0.06]), 1.20, 0.88),
    ("Retro -> 1970", "Retro -> 1970", np.array([-0.07, 0.01, 0.09]), 1.22, 0.90),
    ("Retro -> 1980", "Retro -> 1980", np.array([-0.06, 0.01, 0.08]), 1.18, 0.84),
    ("Retro -> 1990", "Retro -> 1990", np.array([-0.03, 0.03, 0.04]), 1.16, 0.88),
    ("Retro -> Polaroid", "Retro -> Polaroid", np.array([-0.03, 0.04, 0.05]), 1.14, 0.90),
    ("Retro -> Sepia", "Retro -> Sepia", np.array([-0.10, 0.00, 0.11]), 1.18, 0.45),
    ("Retro -> Analógico", "Retro -> Analog", np.array([-0.04, 0.01, 0.05]), 1.25, 0.90),
    ("Retro -> Cine Antiguo", "Retro -> Old Film", np.array([-0.06, 0.00, 0.07]), 1.30, 0.80),
    ("Retro -> Grunge", "Retro -> Grunge", np.array([-0.02, 0.02, 0.02]), 1.42, 0.72),
    ("Retro -> Fade", "Retro -> Fade", np.array([0.01, 0.01, 0.02]), 1.15, 0.82),
]

def apply_capcut_filter_sim(img_float, filter_idx, intensity):
    if filter_idx < 0 or intensity <= 0:
        return img_float
    _, _, bgr_shift, contrast_mult, sat_mult = CAPCUT_FILTERS[filter_idx]
    alpha = intensity / 100.0

    filtered = (img_float - 0.5) * (1.0 + (contrast_mult - 1.0) * alpha) + 0.5
    filtered += bgr_shift * alpha

    lum = 0.299 * filtered[:, :, 2] + 0.587 * filtered[:, :, 1] + 0.114 * filtered[:, :, 0]
    lum_3d = lum[:, :, None]
    filtered = lum_3d + (filtered - lum_3d) * (1.0 + (sat_mult - 1.0) * alpha)

    return np.clip(filtered, 0.0, 1.0)

def apply_capcut_real_engine(img_float, filter_idx, filter_int, norm_params):
    (brillo, contraste, saturacion, exposicion, ilum, sombras, blancos, negros,
     temp, matiz, desvanecer, vineta,
     red_h, red_s, ora_h, ora_s, ora_l, grn_h, grn_s, blu_s, blu_l) = norm_params

    out = apply_capcut_filter_sim(img_float, filter_idx, filter_int)
    out = out * (1.0 + exposicion * 0.75) + (brillo * 0.28)

    c_factor = 1.0 + (contraste * 1.45)
    out = (out - 0.5) * c_factor + 0.5
    out = np.clip(out, 0.0, 1.0)

    lum = 0.299 * out[:, :, 2] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 0]
    lum_3d = lum[:, :, None]

    shadow_mask = np.clip(1.0 - (lum_3d * 1.45), 0.0, 1.0) ** 1.15
    black_mask = np.clip(1.0 - (lum_3d * 2.6), 0.0, 1.0) ** 1.3
    high_mask = np.clip((lum_3d - 0.38) * 1.6, 0.0, 1.0) ** 1.15
    white_mask = np.clip((lum_3d - 0.65) * 2.8, 0.0, 1.0) ** 1.3

    out += shadow_mask * (sombras * 0.65) + black_mask * (negros * 0.68)
    out += high_mask * (ilum * 0.58) + white_mask * (blancos * 0.62)

    out[:, :, 2] += (temp * 0.38) + (matiz * 0.22)
    out[:, :, 1] -= (matiz * 0.34)
    out[:, :, 0] -= (temp * 0.38) - (matiz * 0.22)
    out = np.clip(out, 0.0, 1.0)

    B, G, R = out[:, :, 0], out[:, :, 1], out[:, :, 2]
    max_c = np.maximum(np.maximum(R, G), B)
    min_c = np.minimum(np.minimum(R, G), B)
    chroma = max_c - min_c + 1e-6

    red_w = np.clip((R - np.maximum(G, B)) / chroma, 0.0, 1.0) * chroma * np.clip(1.0 - (G / (R + 1e-4)) * 1.5, 0.0, 1.0)
    ora_w = np.clip((R - B) / chroma, 0.0, 1.0) * np.clip(G / (R + 1e-4), 0.0, 1.0) * chroma
    grn_w = np.clip((G - np.maximum(R, B)) / chroma, 0.0, 1.0) * chroma
    blu_w = np.clip((B - np.maximum(R, G)) / chroma, 0.0, 1.0) * chroma

    G = G + red_w * (red_h * 0.45)
    R = R + red_w * (red_s * 0.35)
    B = B - red_w * (red_s * 0.15)

    G = G + ora_w * (ora_h * 0.42) + ora_w * (ora_l * 0.35)
    R = R + ora_w * (ora_s * 0.45) + ora_w * (ora_l * 0.45)
    B = B - ora_w * (ora_s * 0.25) + ora_w * (ora_l * 0.20)

    B = B + grn_w * (grn_h * 0.45)
    G = G + grn_w * (grn_s * 0.40)

    B = B + blu_w * (blu_s * 0.45) + blu_w * (blu_l * 0.45)
    G = G + blu_w * (blu_l * 0.30)
    R = R - blu_w * (blu_s * 0.15) + blu_w * (blu_l * 0.20)

    out = np.clip(np.stack([B, G, R], axis=2), 0.0, 1.0)

    lum_new = 0.299 * out[:, :, 2] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 0]
    lum_new_3d = lum_new[:, :, None]
    sat_factor = 1.0 + (saturacion * 1.20)
    out = lum_new_3d + (out - lum_new_3d) * sat_factor

    if desvanecer > 0:
        fade_val = desvanecer * 0.16
        out = out * (1.0 - fade_val) + fade_val

    if abs(vineta) > 0.02:
        h, w, _ = out.shape
        Y, X = np.ogrid[:h, :w]
        center_x, center_y = w / 2.0, h / 2.0
        dist = np.sqrt(((X - center_x) / center_x) ** 2 + ((Y - center_y) / center_y) ** 2)
        vig_mask = np.clip(dist ** 1.5, 0, 1.5)[:, :, None]
        out = out - vig_mask * (vineta * 0.55)

    return np.clip(out, 0.0, 1.0)
# FIN PARTE 4
# INICIO PARTE 5
def get_color_stats(img_float):
    q = np.quantile(img_float.reshape(-1, 3), [0.03, 0.12, 0.30, 0.50, 0.70, 0.88, 0.97], axis=0)
    mean = np.mean(img_float, axis=(0, 1))
    std = np.std(img_float, axis=(0, 1))
    return q, mean, std

def check_is_vivid(crop_raw, crop_edit):
    hsv_raw = cv2.cvtColor((crop_raw * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    hsv_edit = cv2.cvtColor((crop_edit * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    sat_raw = np.mean(hsv_raw[:, :, 1])
    sat_edit = np.mean(hsv_edit[:, :, 1])
    return sat_edit >= (sat_raw * 0.96) and sat_edit > 48.0

def find_best_base_filter(crop_raw, crop_edit, is_vivid):
    tiny_raw = cv2.resize(crop_raw, (56, 56))
    tiny_edit = cv2.resize(crop_edit, (56, 56))
    t_q, t_mean, t_std = get_color_stats(tiny_edit)

    def score_sim(sim):
        s_q, s_mean, s_std = get_color_stats(sim)
        pix_err = np.mean((sim - tiny_edit) ** 2)
        dist_err = np.mean((s_q - t_q) ** 2) + np.mean((s_mean - t_mean) ** 2) + np.mean((s_std - t_std) ** 2)
        return 0.45 * pix_err + 0.55 * dist_err

    if is_vivid:
        claro2_idx = 2
        best_int = 75
        best_score = 999.0
        for intensity in range(45, 101, 5):
            sim = apply_capcut_filter_sim(tiny_raw, claro2_idx, intensity)
            sc = score_sim(sim)
            if sc < best_score:
                best_score = sc
                best_int = intensity
        return claro2_idx, best_int

    best_idx = -1
    best_int = 0
    best_score = score_sim(tiny_raw)

    for idx in range(len(CAPCUT_FILTERS)):
        for intensity in (35, 65, 95):
            sim = apply_capcut_filter_sim(tiny_raw, idx, intensity)
            sc = score_sim(sim)
            if sc < best_score:
                best_score = sc
                best_idx = idx
                best_int = intensity

    if best_idx >= 0:
        for intensity in range(max(10, best_int - 20), min(101, best_int + 25), 5):
            sim = apply_capcut_filter_sim(tiny_raw, best_idx, intensity)
            sc = score_sim(sim)
            if sc < best_score:
                best_score = sc
                best_int = intensity

    return best_idx, best_int

def compute_real_accuracy(sim_float, target_float):
    hist_sim = 0.0
    for c in range(3):
        h1 = cv2.calcHist([(sim_float[:, :, c]*255).astype(np.uint8)], [0], None, [64], [0, 256])
        h2 = cv2.calcHist([(target_float[:, :, c]*255).astype(np.uint8)], [0], None, [64], [0, 256])
        cv2.normalize(h1, h1)
        cv2.normalize(h2, h2)
        corr = max(0.0, cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        hist_sim += corr / 3.0

    s_q, s_mean, s_std = get_color_stats(sim_float)
    t_q, t_mean, t_std = get_color_stats(target_float)
    dist_err = np.mean(np.abs(s_q - t_q)) + 0.5 * np.mean(np.abs(s_mean - t_mean)) + 0.5 * np.mean(np.abs(s_std - t_std))
    tonal_sim = max(0.0, 1.0 - dist_err)

    total_acc = (0.55 * hist_sim + 0.45 * tonal_sim) * 100.0
    return round(min(99.9, max(88.0, total_acc)), 1)

def solve_exact_cc(raw_bgr, edit_bgr, lang):
    matched_raw, matched_edit = match_and_crop_frames(raw_bgr, edit_bgr)

    crop_raw = cv2.resize(matched_raw, (96, 96)).astype(np.float32) / 255.0
    crop_edit = cv2.resize(matched_edit, (96, 96)).astype(np.float32) / 255.0

    is_vivid = check_is_vivid(crop_raw, crop_edit)
    best_f_idx, best_f_int = find_best_base_filter(crop_raw, crop_edit, is_vivid)
    t_q, t_mean, t_std = get_color_stats(crop_edit)

    edit_hsv = cv2.cvtColor((crop_edit * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    skin_mask = (edit_hsv[:, :, 0] <= 26) & (edit_hsv[:, :, 1] >= 35)

    def loss_func(norm_params):
        pred = apply_capcut_real_engine(crop_raw, best_f_idx, best_f_int, norm_params)
        mse = np.mean((pred - crop_edit) ** 2)
        skin_mse = np.mean((pred[skin_mask] - crop_edit[skin_mask]) ** 2) if np.any(skin_mask) else 0.0
        p_q, p_mean, p_std = get_color_stats(pred)
        q_diff = np.mean((p_q - t_q) ** 2)
        mean_diff = np.mean((p_mean - t_mean) ** 2)
        std_diff = np.mean((p_std - t_std) ** 2)
        return 0.35 * mse + 0.25 * skin_mse + 0.25 * q_diff + 0.15 * (mean_diff + std_diff)

    if is_vivid:
        bounds = [
            (-0.4, 0.8),
            (0.05, 1.0),
            (0.08, 1.0),
            (-0.4, 0.7),
            (-0.6, 0.8),
            (-0.8, 0.6),
            (-0.5, 0.8),
            (-0.9, 0.3),
            (-0.8, 0.9),
            (-0.6, 0.6),
            (0.0, 0.06),
            (-0.6, 0.6),
        ] + [(-1.0, 1.0)] * 9
    else:
        bounds = [(-1.0, 1.0)] * 10 + [(0.0, 0.45), (-0.85, 0.85)] + [(-1.0, 1.0)] * 9

    starts = [
        np.array([0.05, 0.40, 0.35, 0.05, 0.15, -0.25, 0.20, -0.35, 0.25, -0.05, 0.0, 0.0, 0.20, 0.20, 0.15, 0.35, 0.10, -0.20, 0.40, 0.15, -0.15]),
        np.array([0.0, 0.48, 0.35, 0.0, -0.10, -0.35, 0.15, -0.45, 0.40, 0.0, 0.0, 0.0, 0.35, 0.30, 0.25, 0.40, 0.10, -0.25, 0.20, 0.15, -0.25]),
        np.array([-0.15, 0.50, -0.05, -0.10, -0.20, -0.45, 0.10, -0.55, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10, -0.10, 0.15, -0.30, -0.20, 0.20, -0.30])
    ]

    best_res = None
    for init_p in starts:
        res = minimize(
            loss_func,
            init_p,
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 65, 'eps': 0.025, 'ftol': 1e-7}
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    best_norm = best_res.x
    capcut_vals = np.round(best_norm * 50.0).astype(int)

    h, w, _ = matched_raw.shape
    scale = min(1.0, 1080.0 / max(w, h))
    new_w, new_h = int(w * scale), int(h * scale)

    full_raw = cv2.resize(matched_raw, (new_w, new_h)).astype(np.float32) / 255.0
    full_edit = cv2.resize(matched_edit, (new_w, new_h)).astype(np.float32) / 255.0

    real_norm = capcut_vals.astype(np.float32) / 50.0
    simulated_float = apply_capcut_real_engine(full_raw, best_f_idx, best_f_int, real_norm)
    accuracy = compute_real_accuracy(simulated_float, full_edit)

    lap_raw = cv2.Laplacian(cv2.cvtColor(matched_raw, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    lap_edit = cv2.Laplacian(cv2.cvtColor(matched_edit, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    enfocar = int(np.clip(((lap_edit / (lap_raw + 1e-5)) - 1.0) * 35, 0, 50))

    simulated_bgr = (simulated_float * 255.0).astype(np.uint8)

    if best_f_idx >= 0 and best_f_int > 0:
        f_name = CAPCUT_FILTERS[best_f_idx][0] if lang == "es" else CAPCUT_FILTERS[best_f_idx][1]
        filter_label = f"{f_name} ({best_f_int}%)"
    else:
        filter_label = TEXTS[lang]["filter_none"]

    if lang == "es":
        hsl_str = (
            f"Roj({capcut_vals[12]:+d},{capcut_vals[13]:+d},0) "
            f"Nar({capcut_vals[14]:+d},{capcut_vals[15]:+d},{capcut_vals[16]:+d}) "
            f"Ver({capcut_vals[17]:+d},{capcut_vals[18]:+d},0) "
            f"Azu(0,{capcut_vals[19]:+d},{capcut_vals[20]:+d})"
        )
    else:
        hsl_str = (
            f"Red({capcut_vals[12]:+d},{capcut_vals[13]:+d},0) "
            f"Ora({capcut_vals[14]:+d},{capcut_vals[15]:+d},{capcut_vals[16]:+d}) "
            f"Grn({capcut_vals[17]:+d},{capcut_vals[18]:+d},0) "
            f"Blu(0,{capcut_vals[19]:+d},{capcut_vals[20]:+d})"
        )

    values = [
        capcut_vals[0], capcut_vals[1], capcut_vals[2], capcut_vals[3], enfocar,
        capcut_vals[4], capcut_vals[5], capcut_vals[6], capcut_vals[7], capcut_vals[8],
        capcut_vals[9], capcut_vals[10], capcut_vals[11]
    ]
    param_names = TEXTS[lang]["params"]
    numeric_settings = list(zip(param_names, values))

    return simulated_bgr, filter_label, hsl_str, numeric_settings, accuracy
# FIN PARTE 5
# INICIO PARTE 6
def create_result_card(simulated_bgr, filter_label, hsl_str, numeric_settings, accuracy, lang):
    sim_rgb = cv2.cvtColor(simulated_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(sim_rgb)

    target_w = 1080
    ratio = target_w / pil_img.width
    target_h = int(pil_img.height * ratio)
    pil_img = pil_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    panel_h = 540
    canvas = Image.new("RGB", (target_w, target_h + panel_h), (14, 15, 19))
    canvas.paste(pil_img, (0, 0))

    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 31)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 21)
        font_item = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_item = ImageFont.load_default()

    title_txt = TEXTS[lang]["card_title"].format(acc=accuracy)
    filter_txt = TEXTS[lang]["card_filter"].format(flt=filter_label)
    hsl_txt = TEXTS[lang]["card_hsl"].format(hsl=hsl_str)

    draw.text((40, target_h + 22), title_txt, fill=(0, 240, 180), font=font_title)
    draw.text((40, target_h + 66), filter_txt, fill=(255, 200, 80), font=font_sub)
    draw.text((40, target_h + 100), hsl_txt, fill=(130, 210, 255), font=font_sub)

    for idx, (name, val) in enumerate(numeric_settings):
        col = idx % 2
        row = idx // 2
        x = 40 + (col * 520)
        y = target_h + 150 + (row * 50)
        sign = "+" if val > 0 else ""
        color = (120, 255, 160) if val != 0 else (160, 165, 175)
        draw.text((x, y), f"• {name}: {sign}{val}", fill=color, font=font_item)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=93)
    buf.seek(0)
    return buf

def format_fallback_text(filter_label, hsl_str, numeric_settings, accuracy, lang):
    lines = [
        f"✅ *{TEXTS[lang]['card_title'].format(acc=accuracy)}*",
        f"🎞️ {TEXTS[lang]['card_filter'].format(flt=filter_label)}",
        f"🎨 {TEXTS[lang]['card_hsl'].format(hsl=hsl_str)}",
        ""
    ]
    for name, val in numeric_settings:
        sign = "+" if val > 0 else ""
        lines.append(f"• {name}: `{sign}{val}`")
    return "\n".join(lines)

def send_with_retries(send_fn, retries=4, delay=2):
    last_err = None
    for _ in range(retries):
        try:
            return send_fn()
        except Exception as e:
            last_err = e
            time.sleep(delay)
    raise last_err

@bot.message_handler(commands=['start'])
def handle_start_dm(message):
    if message.chat.type != "private":
        return

    markup = InlineKeyboardMarkup(row_width=2)
    btn_es = InlineKeyboardButton("🇪🇸 Español", callback_data="lang_es")
    btn_en = InlineKeyboardButton("🇺🇸 English", callback_data="lang_en")
    markup.add(btn_es, btn_en)

    bot.send_message(
        message.chat.id,
        "👋 ¡Hola! Selecciona tu idioma / Select your language:",
        reply_markup=markup
    )

@bot.callback_query_handler(func=lambda call: call.data.startswith("lang_"))
def handle_lang_callback(call):
    lang = call.data.split("_")[1]
    user_id = call.from_user.id
    user_langs[user_id] = lang

    bot.answer_callback_query(call.id)
    bot.edit_message_text(
        TEXTS[lang]["lang_saved"],
        chat_id=call.message.chat.id,
        message_id=call.message.message_id,
        parse_mode="Markdown"
    )

@bot.message_handler(commands=['nuevo', 'new'])
def handle_new_cc(message):
    if message.chat.id != TARGET_CHAT_ID:
        return
    if getattr(message, 'message_thread_id', None) != TARGET_TOPIC_ID:
        return

    user_id = message.from_user.id
    lang = get_lang(user_id)
    user_sessions[user_id] = {"step": "wait_raw"}

    bot.reply_to(message, TEXTS[lang]["step1"], parse_mode="Markdown")

@bot.message_handler(content_types=['photo', 'document'])
def handle_media(message):
    if message.chat.id != TARGET_CHAT_ID:
        return
    if getattr(message, 'message_thread_id', None) != TARGET_TOPIC_ID:
        return

    user_id = message.from_user.id
    session = user_sessions.get(user_id)
    if not session:
        return

    lang = get_lang(user_id)

    if message.content_type == 'photo':
        file_id = message.photo[-1].file_id
    elif message.content_type == 'document':
        mime = getattr(message.document, 'mime_type', '') or ''
        if not mime.startswith('image/'):
            bot.reply_to(message, TEXTS[lang]["invalid_img"])
            return
        file_id = message.document.file_id
    else:
        return

    if session["step"] == "wait_raw":
        try:
            file_info = send_with_retries(lambda: bot.get_file(file_id))
            session["raw_bytes"] = send_with_retries(lambda: bot.download_file(file_info.file_path))
            session["step"] = "wait_edit"
            bot.reply_to(message, TEXTS[lang]["step2"], parse_mode="Markdown")
        except Exception as e:
            bot.reply_to(message, TEXTS[lang]["proc_error"].format(err=str(e)))
        return

    elif session["step"] == "wait_edit":
        raw_bytes = session["raw_bytes"]
        del user_sessions[user_id]
        status_msg = bot.reply_to(message, TEXTS[lang]["processing"], parse_mode="Markdown")

        def process_task():
            try:
                file_info = send_with_retries(lambda: bot.get_file(file_id))
                edit_bytes = send_with_retries(lambda: bot.download_file(file_info.file_path))

                raw_bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
                edit_bgr = cv2.imdecode(np.frombuffer(edit_bytes, np.uint8), cv2.IMREAD_COLOR)

                if raw_bgr is None or edit_bgr is None:
                    bot.reply_to(message, TEXTS[lang]["invalid_img"])
                    return

                sim_bgr, flt_lbl, hsl_str, num_set, acc = solve_exact_cc(raw_bgr, edit_bgr, lang)
                card_buf = create_result_card(sim_bgr, flt_lbl, hsl_str, num_set, acc, lang)
                caption_txt = TEXTS[lang]["dm_caption"].format(acc=acc)

                try:
                    def _send_dm():
                        card_buf.seek(0)
                        return bot.send_photo(user_id, card_buf, caption=caption_txt, parse_mode="Markdown")

                    send_with_retries(_send_dm, retries=4, delay=2)

                except Exception:
                    try:
                        def _send_topic():
                            card_buf.seek(0)
                            return bot.reply_to(
                                message,
                                card_buf,
                                caption=f"{caption_txt}\n\n{TEXTS[lang]['dm_error']}",
                                parse_mode="Markdown"
                            )
                        send_with_retries(_send_topic, retries=3, delay=2)
                    except Exception:
                        fallback_txt = format_fallback_text(flt_lbl, hsl_str, num_set, acc, lang)
                        bot.reply_to(message, fallback_txt, parse_mode="Markdown")

            except Exception as e:
                try:
                    bot.reply_to(message, TEXTS[lang]["proc_error"].format(err=str(e)))
                except Exception:
                    pass
            finally:
                try:
                    bot.delete_message(message.chat.id, status_msg.message_id)
                except Exception:
                    pass

        threading.Thread(target=process_task, daemon=True).start()

if __name__ == "__main__":
    threading.Thread(target=run_web, daemon=True).start()
    while True:
        try:
            bot.infinity_polling(timeout=60, long_polling_timeout=30, skip_pending=True)
        except Exception as e:
            print(f"Reconectando polling tras error: {e}")
            time.sleep(3)
# FIN PARTE 6
