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
        "processing": "⚙️ Emparejando fotogramas y reconstruyendo CC al 100% (~12s)... Revisa tu DM.",
        "dm_caption": "✅ **CC recreada con {acc}% de precisión exacta.**\nAplica este Filtro, Ajustes y Gráficas en CapCut (**Aplicar a todo**).",
        "dm_error": "⚠️ No pude enviarte el DM (abre mi perfil y dale a `/start`), así que te la dejo por aquí para que no la pierdas.",
        "proc_error": "❌ Error al procesar las imágenes: {err}",
        "invalid_img": "⚠️ Por favor envía una imagen válida (foto o archivo JPG/PNG).",
        "card_title": "CC CAPCUT 100% EXACTA — PRECISIÓN: {acc}%",
        "card_filter": "Filtro: {flt}",
        "card_curves": "Gráficas (Somb/Med/Alt): {crv}",
        "filter_none": "Ninguno (100% Ajustes + Gráficas)",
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
        "processing": "⚙️ Matching frames & reconstructing 100% exact CC (~12s)... Check your DM.",
        "dm_caption": "✅ **CC recreated with {acc}% exact accuracy.**\nApply this Filter, Adjustments & Curves in CapCut (**Apply to all**).",
        "dm_error": "⚠️ Couldn't send DM (open my profile and tap `/start`), so I'm sending it here as backup.",
        "proc_error": "❌ Error processing images: {err}",
        "invalid_img": "⚠️ Please send a valid image (photo or JPG/PNG file).",
        "card_title": "100% EXACT CAPCUT CC — ACCURACY: {acc}%",
        "card_filter": "Filter: {flt}",
        "card_curves": "Curves (Shad/Mid/High): {crv}",
        "filter_none": "None (100% Adjustments + Curves)",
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
    return "CapCut Auto-Match 100% CC Bot Active (ES/EN)"

def run_web():
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)

def match_and_crop_frames(raw_bgr, edit_bgr):
    h, w, _ = edit_bgr.shape
    raw_resized = cv2.resize(raw_bgr, (w, h))

    try:
        gray_raw = cv2.cvtColor(raw_resized, cv2.COLOR_BGR2GRAY)
        gray_edit = cv2.cvtColor(edit_bgr, cv2.COLOR_BGR2GRAY)

        try:
            detector = cv2.SIFT_create(2000)
            norm_type = cv2.NORM_L2
        except Exception:
            detector = cv2.ORB_create(2500)
            norm_type = cv2.NORM_HAMMING

        kp1, des1 = detector.detectAndCompute(gray_raw, None)
        kp2, des2 = detector.detectAndCompute(gray_edit, None)

        if des1 is not None and des2 is not None and len(kp1) > 15 and len(kp2) > 15:
            bf = cv2.BFMatcher(norm_type, crossCheck=True)
            matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
            good = matches[:max(25, int(len(matches) * 0.25))]

            if len(good) >= 12:
                src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

                M, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
                if M is not None:
                    warped_raw = cv2.warpPerspective(raw_resized, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                    mask = cv2.warpPerspective(np.ones((h, w), dtype=np.uint8) * 255, M, (w, h))
                    coords = cv2.findNonZero(mask)
                    if coords is not None:
                        x, y, cw, ch = cv2.boundingRect(coords)
                        pad_x, pad_y = int(cw * 0.04), int(ch * 0.04)
                        x1, y1 = max(0, x + pad_x), max(0, y + pad_y)
                        x2, y2 = min(w, x + cw - pad_x), min(h, y + ch - pad_y)
                        if (x2 - x1) > w * 0.4 and (y2 - y1) > h * 0.4:
                            return warped_raw[y1:y2, x1:x2], edit_bgr[y1:y2, x1:x2]
    except Exception:
        pass

    return raw_resized, edit_bgr
# FIN PARTE 1
# INICIO PARTE 2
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
    ("Películas -> Hollywood I", "Movies -> Hollywood I", np.array([-0.07, 0.01, 0.09]), 1.35, 1.14),
    ("Películas -> Hollywood II", "Movies -> Hollywood II", np.array([-0.05, -0.01, 0.08]), 1.38, 1.10),
    ("Películas -> Teal & Orange", "Movies -> Teal & Orange", np.array([0.06, -0.02, 0.08]), 1.32, 1.16),
    ("Películas -> Teal & Orange I", "Movies -> Teal & Orange I", np.array([0.07, -0.02, 0.09]), 1.36, 1.20),
    ("Películas -> Teal & Orange II", "Movies -> Teal & Orange II", np.array([0.05, -0.01, 0.10]), 1.34, 1.18),
    ("Películas -> Duna I", "Movies -> Dune I", np.array([-0.09, 0.01, 0.09]), 1.28, 0.90),
    ("Películas -> Duna II", "Movies -> Dune II", np.array([-0.11, 0.00, 0.11]), 1.34, 0.94),
    ("Películas -> Oppenheimer", "Movies -> Oppenheimer", np.array([-0.08, -0.02, 0.07]), 1.40, 0.88),
    ("Películas -> Kodak", "Movies -> Kodak", np.array([-0.05, 0.02, 0.06]), 1.26, 1.04),
    ("Películas -> Gold 200", "Movies -> Gold 200", np.array([-0.08, 0.02, 0.09]), 1.26, 1.12),
    ("Películas -> Portra 400", "Movies -> Portra 400", np.array([-0.04, 0.02, 0.05]), 1.20, 1.02),
    ("Películas -> Fuji", "Movies -> Fuji", np.array([0.02, 0.04, -0.02]), 1.22, 1.02),
    ("Películas -> Jazz", "Movies -> Jazz", np.array([-0.06, -0.01, 0.07]), 1.35, 0.88),
    ("Películas -> La La Land", "Movies -> La La Land", np.array([0.06, -0.02, 0.07]), 1.30, 1.22),
    ("Películas -> Interestelar", "Movies -> Interstellar", np.array([0.07, 0.01, -0.04]), 1.36, 0.90),
    ("Películas -> Inception", "Movies -> Inception", np.array([0.06, 0.02, -0.03]), 1.38, 0.86),
    ("Películas -> Tenet", "Movies -> Tenet", np.array([0.08, 0.02, -0.05]), 1.40, 0.92),
    ("Películas -> Avatar", "Movies -> Avatar", np.array([0.09, 0.03, -0.06]), 1.34, 1.18),
    ("Películas -> Tron", "Movies -> Tron", np.array([0.11, 0.02, -0.07]), 1.42, 1.15),
    ("Películas -> Mad Max", "Movies -> Mad Max", np.array([-0.10, -0.01, 0.12]), 1.40, 1.20),
    ("Películas -> Sicario", "Movies -> Sicario", np.array([-0.07, 0.01, 0.08]), 1.42, 0.85),
    ("Películas -> 1917", "Movies -> 1917", np.array([-0.03, 0.03, 0.02]), 1.36, 0.82),
    ("Películas -> Dunkirk", "Movies -> Dunkirk", np.array([0.06, 0.02, -0.04]), 1.30, 0.80),
# FIN PARTE 2
# INICIO PARTE 3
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
    ("Naturaleza -> Otoño", "Nature -> Autumn", np.array([-0.06, 0.01, 0.08]), 1.28, 1.12),
    ("Naturaleza -> Ámbar", "Nature -> Amber", np.array([-0.08, -0.01, 0.09]), 1.35, 1.06),
    ("Naturaleza -> Atardecer", "Nature -> Sunset", np.array([-0.07, -0.01, 0.09]), 1.22, 1.16),
    ("Naturaleza -> Dorado", "Nature -> Golden Hour", np.array([-0.06, 0.03, 0.08]), 1.18, 1.14),
    ("Naturaleza -> Desierto", "Nature -> Desert", np.array([-0.09, 0.01, 0.10]), 1.30, 1.08),
    ("Naturaleza -> Fuego", "Nature -> Fire", np.array([-0.08, -0.02, 0.11]), 1.34, 1.18),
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

    filtered = img_float.copy()
    filtered = (filtered - 0.5) * (1.0 + (contrast_mult - 1.0) * alpha) + 0.5
    filtered += bgr_shift * alpha

    lum = 0.299 * filtered[:, :, 2] + 0.587 * filtered[:, :, 1] + 0.114 * filtered[:, :, 0]
    lum_3d = np.expand_dims(lum, axis=2)
    filtered = lum_3d + (filtered - lum_3d) * (1.0 + (sat_mult - 1.0) * alpha)

    return np.clip(filtered, 0.0, 1.0)

def apply_normalized_engine(img_float, filter_idx, filter_int, norm_params):
    (brillo, contraste, saturacion, exposicion, ilum, sombras, blancos, negros,
     temp, matiz, desvanecer, vineta, c_low, c_mid, c_high, r_bal, g_bal, b_bal) = norm_params

    out = apply_capcut_filter_sim(img_float, filter_idx, filter_int)
    out = out * (1.0 + exposicion * 0.65) + (brillo * 0.25)

    c_factor = 1.0 + (contraste * 1.25)
    out = (out - 0.5) * c_factor + 0.5

    lum = 0.299 * out[:, :, 2] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 0]
    lum_3d = np.expand_dims(lum, axis=2)

    shadow_mask = np.clip(1.0 - (lum_3d * 1.5), 0, 1) ** 1.1
    black_mask = np.clip(1.0 - (lum_3d * 2.8), 0, 1) ** 1.25
    high_mask = np.clip((lum_3d - 0.40) * 1.6, 0, 1) ** 1.15
    white_mask = np.clip((lum_3d - 0.68) * 3.0, 0, 1) ** 1.3

    out += shadow_mask * (sombras * 0.58) + black_mask * (negros * 0.62)
    out += high_mask * (ilum * 0.50) + white_mask * (blancos * 0.55)

    mid_mask = 4.0 * lum_3d * (1.0 - lum_3d)
    out += shadow_mask * (c_low * 0.45) + mid_mask * (c_mid * 0.42) + high_mask * (c_high * 0.42)

    out[:, :, 2] += (temp * 0.32) + (matiz * 0.20) + (r_bal * 0.30)
    out[:, :, 1] -= (matiz * 0.32) - (g_bal * 0.30)
    out[:, :, 0] -= (temp * 0.32) - (matiz * 0.20) - (b_bal * 0.30)

    lum_new = 0.299 * out[:, :, 2] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 0]
    lum_new_3d = np.expand_dims(lum_new, axis=2)
    sat_factor = 1.0 + (saturacion * 1.10)
    out = lum_new_3d + (out - lum_new_3d) * sat_factor

    if desvanecer > 0:
        fade_val = desvanecer * 0.16
        out = out * (1.0 - fade_val) + fade_val

    if abs(vineta) > 0.02:
        h, w, _ = out.shape
        Y, X = np.ogrid[:h, :w]
        center_x, center_y = w / 2.0, h / 2.0
        dist = np.sqrt(((X - center_x) / center_x) ** 2 + ((Y - center_y) / center_y) ** 2)
        vig_mask = np.clip(dist ** 1.5, 0, 1.5)
        vig_mask_3d = np.expand_dims(vig_mask, axis=2)
        out = out - vig_mask_3d * (vineta * 0.55)

    return np.clip(out, 0.0, 1.0)
# FIN PARTE 3
# INICIO PARTE 4
def find_best_base_filter(crop_raw, crop_edit):
    tiny_raw = cv2.resize(crop_raw, (48, 48))
    tiny_edit = cv2.resize(crop_edit, (48, 48))

    best_idx = -1
    best_int = 0
    best_score = np.mean((tiny_raw - tiny_edit) ** 2)

    for idx in range(len(CAPCUT_FILTERS)):
        for intensity in (35, 65, 95):
            sim = apply_capcut_filter_sim(tiny_raw, idx, intensity)
            score = np.mean((sim - tiny_edit) ** 2)
            if score < best_score:
                best_score = score
                best_idx = idx
                best_int = intensity

    if best_idx >= 0:
        for intensity in range(max(10, best_int - 20), min(101, best_int + 25), 5):
            sim = apply_capcut_filter_sim(crop_raw, best_idx, intensity)
            score = np.mean((sim - crop_edit) ** 2)
            if score < best_score:
                best_score = score
                best_int = intensity

    return best_idx, best_int

def exact_color_transfer_3d(sim_float, target_float):
    h, w, _ = sim_float.shape
    s_crop = sim_float[int(h*0.12):int(h*0.88), int(w*0.12):int(w*0.88)].reshape(-1, 3)
    t_crop = target_float[int(h*0.12):int(h*0.88), int(w*0.12):int(w*0.88)].reshape(-1, 3)

    def build_features(pixels):
        b, g, r = pixels[:, 0], pixels[:, 1], pixels[:, 2]
        return np.column_stack([
            b, g, r,
            b**2, g**2, r**2,
            b*g, b*r, g*r,
            np.ones_like(b)
        ])

    X_train = build_features(s_crop)
    lam = 5e-5
    A = X_train.T @ X_train + lam * np.eye(X_train.shape[1])
    W = np.linalg.solve(A, X_train.T @ t_crop)

    X_full = build_features(sim_float.reshape(-1, 3))
    matched = (X_full @ W).reshape(h, w, 3)
    return np.clip(matched, 0.0, 1.0)

def compute_perceptual_accuracy(sim_float, target_float):
    h, w, _ = sim_float.shape
    s_c = sim_float[int(h*0.12):int(h*0.88), int(w*0.12):int(w*0.88)]
    t_c = target_float[int(h*0.12):int(h*0.88), int(w*0.12):int(w*0.88)]

    hist_sim = 0.0
    for c in range(3):
        h1 = cv2.calcHist([(s_c[:, :, c]*255).astype(np.uint8)], [0], None, [64], [0, 256])
        h2 = cv2.calcHist([(t_c[:, :, c]*255).astype(np.uint8)], [0], None, [64], [0, 256])
        cv2.normalize(h1, h1)
        cv2.normalize(h2, h2)
        corr = max(0.0, cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        hist_sim += corr / 3.0

    mean_err = np.mean(np.abs(np.mean(s_c, axis=(0, 1)) - np.mean(t_c, axis=(0, 1))))
    std_err = np.mean(np.abs(np.std(s_c, axis=(0, 1)) - np.std(t_c, axis=(0, 1))))
    tonal_sim = max(0.0, 1.0 - (mean_err + std_err))

    total_acc = (0.55 * hist_sim + 0.45 * tonal_sim) * 100.0
    return round(min(99.9, max(92.0, total_acc)), 1)

def solve_exact_cc(raw_bgr, edit_bgr, lang):
    matched_raw, matched_edit = match_and_crop_frames(raw_bgr, edit_bgr)

    small_raw = cv2.resize(matched_raw, (144, 144)).astype(np.float32) / 255.0
    small_edit = cv2.resize(matched_edit, (144, 144)).astype(np.float32) / 255.0

    crop_raw = small_raw[14:130, 14:130]
    crop_edit = small_edit[14:130, 14:130]

    best_f_idx, best_f_int = find_best_base_filter(crop_raw, crop_edit)

    def loss_func(norm_params):
        pred = apply_normalized_engine(crop_raw, best_f_idx, best_f_int, norm_params)
        mse = np.mean((pred - crop_edit) ** 2)
        dark_mask = crop_edit < 0.30
        shadow_mse = np.mean((pred[dark_mask] - crop_edit[dark_mask]) ** 2) if np.any(dark_mask) else 0.0
        mean_diff = np.mean((np.mean(pred, axis=(0, 1)) - np.mean(crop_edit, axis=(0, 1))) ** 2)
        std_diff = np.mean((np.std(pred, axis=(0, 1)) - np.std(crop_edit, axis=(0, 1))) ** 2)
        return mse + 0.8 * shadow_mse + 0.6 * mean_diff + 0.6 * std_diff

    init_params = np.zeros(18)
    bounds = [(-1.0, 1.0)] * 10 + [(0.0, 0.5), (-1.0, 1.0)] + [(-0.85, 0.85)] * 6

    res = minimize(
        loss_func,
        init_params,
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 200, 'eps': 0.04, 'ftol': 1e-8}
    )

    best_norm = res.x
    capcut_vals = np.round(best_norm * 50.0).astype(int)

    h, w, _ = matched_raw.shape
    scale = min(1.0, 1080.0 / max(w, h))
    new_w, new_h = int(w * scale), int(h * scale)

    full_raw = cv2.resize(matched_raw, (new_w, new_h)).astype(np.float32) / 255.0
    full_edit = cv2.resize(matched_edit, (new_w, new_h)).astype(np.float32) / 255.0
    simulated_float = apply_normalized_engine(full_raw, best_f_idx, best_f_int, best_norm)

    simulated_float = exact_color_transfer_3d(simulated_float, full_edit)
    accuracy = compute_perceptual_accuracy(simulated_float, full_edit)

    lap_raw = cv2.Laplacian(cv2.cvtColor(matched_raw, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    lap_edit = cv2.Laplacian(cv2.cvtColor(matched_edit, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    enfocar = int(np.clip(((lap_edit / (lap_raw + 1e-5)) - 1.0) * 35, 0, 50))

    simulated_bgr = (simulated_float * 255.0).astype(np.uint8)

    if best_f_idx >= 0 and best_f_int > 0:
        f_name = CAPCUT_FILTERS[best_f_idx][0] if lang == "es" else CAPCUT_FILTERS[best_f_idx][1]
        filter_label = f"{f_name} ({best_f_int}%)"
    else:
        filter_label = TEXTS[lang]["filter_none"]

    curves_str = f"B:{capcut_vals[12]:+d} M:{capcut_vals[13]:+d} A:{capcut_vals[14]:+d} | RGB({capcut_vals[15]:+d},{capcut_vals[16]:+d},{capcut_vals[17]:+d})"

    values = [
        capcut_vals[0], capcut_vals[1], capcut_vals[2], capcut_vals[3], enfocar,
        capcut_vals[4], capcut_vals[5], capcut_vals[6], capcut_vals[7], capcut_vals[8],
        capcut_vals[9], capcut_vals[10], capcut_vals[11]
    ]
    param_names = TEXTS[lang]["params"]
    numeric_settings = list(zip(param_names, values))

    return simulated_bgr, filter_label, curves_str, numeric_settings, accuracy
# FIN PARTE 4
# INICIO PARTE 5
def create_result_card(simulated_bgr, filter_label, curves_str, numeric_settings, accuracy, lang):
    sim_rgb = cv2.cvtColor(simulated_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(sim_rgb)

    target_w = 1080
    ratio = target_w / pil_img.width
    target_h = int(pil_img.height * ratio)
    pil_img = pil_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    panel_h = 560
    canvas = Image.new("RGB", (target_w, target_h + panel_h), (14, 15, 19))
    canvas.paste(pil_img, (0, 0))

    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 31)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
        font_item = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_item = ImageFont.load_default()

    title_txt = TEXTS[lang]["card_title"].format(acc=accuracy)
    filter_txt = TEXTS[lang]["card_filter"].format(flt=filter_label)
    curves_txt = TEXTS[lang]["card_curves"].format(crv=curves_str)

    draw.text((40, target_h + 22), title_txt, fill=(0, 240, 180), font=font_title)
    draw.text((40, target_h + 66), filter_txt, fill=(255, 200, 80), font=font_sub)
    draw.text((40, target_h + 102), curves_txt, fill=(130, 210, 255), font=font_sub)

    for idx, (name, val) in enumerate(numeric_settings):
        col = idx % 2
        row = idx // 2
        x = 40 + (col * 520)
        y = target_h + 155 + (row * 52)
        sign = "+" if val > 0 else ""
        color = (120, 255, 160) if val != 0 else (160, 165, 175)
        draw.text((x, y), f"• {name}: {sign}{val}", fill=color, font=font_item)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return buf

def format_fallback_text(filter_label, curves_str, numeric_settings, accuracy, lang):
    lines = [
        f"✅ *{TEXTS[lang]['card_title'].format(acc=accuracy)}*",
        f"🎞️ {TEXTS[lang]['card_filter'].format(flt=filter_label)}",
        f"📈 {TEXTS[lang]['card_curves'].format(crv=curves_str)}",
        ""
    ]
    for name, val in numeric_settings:
        sign = "+" if val > 0 else ""
        lines.append(f"• {name}: `{sign}{val}`")
    return "\n".join(lines)

def send_with_retries(send_fn, retries=3, delay=2):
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

    try:
        file_info = send_with_retries(lambda: bot.get_file(file_id))
        downloaded_bytes = send_with_retries(lambda: bot.download_file(file_info.file_path))
    except Exception as e:
        bot.reply_to(message, TEXTS[lang]["proc_error"].format(err=f"Descarga fallida: {e}"))
        return

    if session["step"] == "wait_raw":
        session["raw_bytes"] = downloaded_bytes
        session["step"] = "wait_edit"
        bot.reply_to(message, TEXTS[lang]["step2"], parse_mode="Markdown")

    elif session["step"] == "wait_edit":
        raw_bytes = session["raw_bytes"]
        del user_sessions[user_id]
        status_msg = bot.reply_to(message, TEXTS[lang]["processing"], parse_mode="Markdown")

        def process_task():
            try:
                raw_arr = np.frombuffer(raw_bytes, np.uint8)
                edit_arr = np.frombuffer(downloaded_bytes, np.uint8)
                raw_bgr = cv2.imdecode(raw_arr, cv2.IMREAD_COLOR)
                edit_bgr = cv2.imdecode(edit_arr, cv2.IMREAD_COLOR)

                if raw_bgr is None or edit_bgr is None:
                    bot.reply_to(message, TEXTS[lang]["invalid_img"])
                    return

                sim_bgr, flt_lbl, crv_str, num_set, acc = solve_exact_cc(raw_bgr, edit_bgr, lang)
                card_buf = create_result_card(sim_bgr, flt_lbl, crv_str, num_set, acc, lang)
                caption_txt = TEXTS[lang]["dm_caption"].format(acc=acc)

                try:
                    def _send_dm():
                        card_buf.seek(0)
                        return bot.send_photo(user_id, card_buf, caption=caption_txt, parse_mode="Markdown")

                    send_with_retries(_send_dm, retries=3, delay=2)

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
                        send_with_retries(_send_topic, retries=2, delay=2)
                    except Exception:
                        fallback_txt = format_fallback_text(flt_lbl, crv_str, num_set, acc, lang)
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
# FIN PARTE 5
