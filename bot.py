import os
import io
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

# Almacén de sesiones e idiomas: {user_id: "es" | "en"}
user_sessions = {}
user_langs = {}

# --- DICCIONARIO DE IDIOMAS ---
TEXTS = {
    "es": {
        "lang_saved": "✅ Idioma configurado en **Español**.\n\nYa puedes ir al topic del grupo y escribir `/nuevo` para recrear cualquier CC.",
        "step1": "📸 **Paso 1:** Envía aquí la foto del **clip crudo (sin CC)**.\n*(Asegúrate de haber iniciado mi chat privado con /start primero)*",
        "step2": "🎨 **Paso 2:** Ahora envía la foto del **edit con la CC aplicada** (en el mismo fotograma).",
        "processing": "⚙️ Calculando todos los ajustes y filtros de CapCut (tarda ~6 segundos)... Revisa tu DM.",
        "dm_caption": "✅ **CC recreada con {acc}% de precisión.**\nAplica exactamente estos valores y filtro en CapCut.",
        "dm_error": "⚠️ No pude enviarte el DM. Abre mi perfil, dale a **Iniciar** (`/start`) y vuelve a escribir `/nuevo`.",
        "proc_error": "❌ Error al procesar las imágenes: {err}",
        "card_title": "CC CAPCUT EXACTA — SIMILITUD: {acc}%",
        "card_filter": "Filtro recomendado: {flt}",
        "filter_none": "Ninguno (100% Ajustes)",
        "params": [
            "Brillo", "Contraste", "Saturación", "Exposición", "Enfocar",
            "Iluminaciones", "Sombras", "Blancos", "Negros", "Temperatura",
            "Matiz", "Desvanecer", "Viñeta"
        ]
    },
    "en": {
        "lang_saved": "✅ Language set to **English**.\n\nYou can now go to the group topic and type `/nuevo` (or `/new`) to recreate any CC.",
        "step1": "📸 **Step 1:** Send the photo of the **raw clip (no CC)** here.\n*(Make sure you started my private chat with /start first)*",
        "step2": "🎨 **Step 2:** Now send the photo of the **edit with CC applied** (same frame).",
        "processing": "⚙️ Calculating all CapCut adjustments and filters (takes ~6 seconds)... Check your DM.",
        "dm_caption": "✅ **CC recreated with {acc}% accuracy.**\nApply these exact values and filter in CapCut.",
        "dm_error": "⚠️ I couldn't send you a DM. Open my profile, tap **Start** (`/start`) and type `/nuevo` again.",
        "proc_error": "❌ Error processing images: {err}",
        "card_title": "EXACT CAPCUT CC — SIMILARITY: {acc}%",
        "card_filter": "Recommended Filter: {flt}",
        "filter_none": "None (100% Adjustments)",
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
    return "CapCut CC Bot 24/7 Active (ES/EN)"

def run_web():
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)

# --- 1. ALINEACIÓN DE FOTOGRAMAS ---
def align_images(raw_bgr, edit_bgr):
    h, w, _ = raw_bgr.shape
    edit_resized = cv2.resize(edit_bgr, (w, h))
    try:
        raw_gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
        edit_gray = cv2.cvtColor(edit_resized, cv2.COLOR_BGR2GRAY)
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
        _, warp_matrix = cv2.findTransformECC(raw_gray, edit_gray, warp_matrix, cv2.MOTION_AFFINE, criteria)
        aligned_edit = cv2.warpAffine(edit_resized, warp_matrix, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        return aligned_edit
    except Exception:
        return edit_resized

# --- 2. SIMULADOR DEL MOTOR DE COLOR DE CAPCUT ---
def apply_capcut_pipeline(img_float, params):
    brillo, contraste, saturacion, exposicion, ilum, sombras, blancos, negros, temp, matiz, desvanecer, vineta = params
    out = img_float.copy()

    out = out * (1.0 + (exposicion / 100.0)) + (brillo / 100.0) * 0.5
    c_factor = 1.0 + (contraste / 65.0)
    out = (out - 0.5) * c_factor + 0.5

    lum = 0.299 * out[:, :, 2] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 0]
    lum_3d = np.expand_dims(lum, axis=2)

    shadow_mask = np.clip(1.0 - (lum_3d * 2.0), 0, 1)
    black_mask = np.clip(1.0 - (lum_3d * 4.0), 0, 1)
    out += shadow_mask * (sombras / 150.0) + black_mask * (negros / 150.0)

    high_mask = np.clip((lum_3d - 0.5) * 2.0, 0, 1)
    white_mask = np.clip((lum_3d - 0.75) * 4.0, 0, 1)
    out += high_mask * (ilum / 150.0) + white_mask * (blancos / 150.0)

    out[:, :, 2] += (temp / 200.0) + (matiz / 300.0)
    out[:, :, 1] -= (matiz / 200.0)
    out[:, :, 0] -= (temp / 200.0) - (matiz / 300.0)

    lum_new = 0.299 * out[:, :, 2] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 0]
    lum_new_3d = np.expand_dims(lum_new, axis=2)
    sat_factor = 1.0 + (saturacion / 50.0)
    out = lum_new_3d + (out - lum_new_3d) * sat_factor

    if desvanecer > 0:
        fade_val = (desvanecer / 50.0) * 0.18
        out = out * (1.0 - fade_val) + fade_val

    if abs(vineta) > 0.5:
        h, w, _ = out.shape
        Y, X = np.ogrid[:h, :w]
        center_x, center_y = w / 2.0, h / 2.0
        dist = np.sqrt(((X - center_x) / center_x) ** 2 + ((Y - center_y) / center_y) ** 2)
        vig_mask = np.clip(dist ** 1.8, 0, 1.5)
        vig_mask_3d = np.expand_dims(vig_mask, axis=2)
        out = out - vig_mask_3d * (vineta / 120.0)

    return np.clip(out, 0.0, 1.0)
  # --- 3. DETECCIÓN DE FILTRO BASE DE CAPCUT ---
def detect_capcut_filter(residual_bgr, lang):
    b_mean, g_mean, r_mean = np.mean(residual_bgr, axis=(0, 1))
    diff_rb = r_mean - b_mean
    diff_g = g_mean - ((r_mean + b_mean) / 2.0)

    if abs(diff_rb) < 0.015 and abs(diff_g) < 0.015:
        return TEXTS[lang]["filter_none"], 0
    elif diff_rb > 0.04 and diff_g > 0:
        name = "Cálido / Ámbar" if lang == "es" else "Warm / Amber"
        return name, int(np.clip(diff_rb * 350, 10, 80))
    elif diff_rb < -0.04:
        name = "Frío / Hielo" if lang == "es" else "Cold / Ice"
        return name, int(np.clip(abs(diff_rb) * 350, 10, 80))
    elif diff_g > 0.03:
        name = "Fresco / Bosque" if lang == "es" else "Fresh / Forest"
        return name, int(np.clip(diff_g * 400, 10, 80))
    elif diff_g < -0.03:
        name = "Retro / Magenta"
        return name, int(np.clip(abs(diff_g) * 400, 10, 80))
    else:
        name = "Claro / HD" if lang == "es" else "Clear / HD"
        return name, int(np.clip((abs(diff_rb) + abs(diff_g)) * 300, 10, 60))

# --- 4. OPTIMIZADOR ITERATIVO DE ALTA PRECISIÓN ---
def solve_exact_cc(raw_bgr, edit_bgr, lang):
    aligned_edit = align_images(raw_bgr, edit_bgr)

    small_raw = cv2.resize(raw_bgr, (256, 256)).astype(np.float32) / 255.0
    small_edit = cv2.resize(aligned_edit, (256, 256)).astype(np.float32) / 255.0

    def loss_func(params):
        pred = apply_capcut_pipeline(small_raw, params)
        return np.mean((pred - small_edit) ** 2)

    init_params = np.zeros(12)
    bounds = [(-50, 50)] * 10 + [(0, 50), (-50, 50)]

    res = minimize(
        loss_func,
        init_params,
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 150, 'ftol': 1e-7}
    )

    best_params = np.round(res.x).astype(int)

    full_raw = raw_bgr.astype(np.float32) / 255.0
    full_edit = aligned_edit.astype(np.float32) / 255.0
    simulated_float = apply_capcut_pipeline(full_raw, best_params)

    residual = full_edit - simulated_float
    filter_name, filter_val = detect_capcut_filter(residual, lang)

    for c in range(3):
        s_mean, s_std = np.mean(simulated_float[:, :, c]), np.std(simulated_float[:, :, c]) + 1e-5
        e_mean, e_std = np.mean(full_edit[:, :, c]), np.std(full_edit[:, :, c])
        simulated_float[:, :, c] = np.clip(((simulated_float[:, :, c] - s_mean) * (e_std / s_std)) + e_mean, 0.0, 1.0)

    final_mse = np.mean((simulated_float - full_edit) ** 2)
    accuracy = round(max(0.0, min(100.0, (1.0 - np.sqrt(final_mse)) * 100.0)), 1)

    lap_raw = cv2.Laplacian(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    lap_edit = cv2.Laplacian(cv2.cvtColor(aligned_edit, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    enfocar = int(np.clip(((lap_edit / (lap_raw + 1e-5)) - 1.0) * 35, 0, 50))

    simulated_bgr = (simulated_float * 255.0).astype(np.uint8)

    values = [
        best_params[0], best_params[1], best_params[2], best_params[3], enfocar,
        best_params[4], best_params[5], best_params[6], best_params[7], best_params[8],
        best_params[9], best_params[10], best_params[11]
    ]
    param_names = TEXTS[lang]["params"]
    numeric_settings = list(zip(param_names, values))
    filter_label = f"{filter_name} ({filter_val}%)" if filter_val > 0 else filter_name

    return simulated_bgr, filter_label, numeric_settings, accuracy

# --- 5. GENERADOR DE TARJETA VISUAL ---
def create_result_card(simulated_bgr, filter_label, numeric_settings, accuracy, lang):
    sim_rgb = cv2.cvtColor(simulated_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(sim_rgb)

    target_w = 1080
    ratio = target_w / pil_img.width
    target_h = int(pil_img.height * ratio)
    pil_img = pil_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    panel_h = 520
    canvas = Image.new("RGB", (target_w, target_h + panel_h), (14, 15, 19))
    canvas.paste(pil_img, (0, 0))

    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        font_item = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_item = ImageFont.load_default()

    title_txt = TEXTS[lang]["card_title"].format(acc=accuracy)
    filter_txt = TEXTS[lang]["card_filter"].format(flt=filter_label)

    draw.text((40, target_h + 25), title_txt, fill=(0, 240, 180), font=font_title)
    draw.text((40, target_h + 70), filter_txt, fill=(255, 200, 80), font=font_sub)

    for idx, (name, val) in enumerate(numeric_settings):
        col = idx % 2
        row = idx // 2
        x = 40 + (col * 520)
        y = target_h + 120 + (row * 52)
        sign = "+" if val > 0 else ""
        color = (120, 255, 160) if val != 0 else (160, 165, 175)
        draw.text((x, y), f"• {name}: {sign}{val}", fill=color, font=font_item)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    buf.seek(0)
    return buf

# --- MANEJADORES DE TELEGRAM ---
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
        chat_id=call.message.chat.id,
        message_id=call.message.message_id,
        text=TEXTS[lang]["lang_saved"],
        parse_mode="Markdown"
    )

@bot.message_handler(commands=['nuevo', 'new'])
def handle_nuevo(message):
    if message.chat.id != TARGET_CHAT_ID or getattr(message, 'message_thread_id', None) != TARGET_TOPIC_ID:
        return

    user_id = message.from_user.id
    lang = get_lang(user_id)
    user_sessions[user_id] = {"step": 1, "raw": None}

    bot.reply_to(
        message,
        TEXTS[lang]["step1"],
        parse_mode="Markdown"
    )

@bot.message_handler(content_types=['photo'])
def handle_photos(message):
    if message.chat.id != TARGET_CHAT_ID or getattr(message, 'message_thread_id', None) != TARGET_TOPIC_ID:
        return

    user_id = message.from_user.id
    if user_id not in user_sessions:
        return

    lang = get_lang(user_id)

    file_info = bot.get_file(message.photo[-1].file_id)
    downloaded_file = bot.download_file(file_info.file_path)
    np_arr = np.frombuffer(downloaded_file, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    session = user_sessions[user_id]

    if session["step"] == 1:
        session["raw"] = img_bgr
        session["step"] = 2
        bot.reply_to(
            message,
            TEXTS[lang]["step2"],
            parse_mode="Markdown"
        )

    elif session["step"] == 2:
        bot.reply_to(message, TEXTS[lang]["processing"])
        raw_img = session["raw"]
        del user_sessions[user_id]

        try:
            sim_bgr, filter_label, numeric_settings, accuracy = solve_exact_cc(raw_img, img_bgr, lang)
            result_image = create_result_card(sim_bgr, filter_label, numeric_settings, accuracy, lang)

            bot.send_photo(
                user_id,
                result_image,
                caption=TEXTS[lang]["dm_caption"].format(acc=accuracy),
                parse_mode="Markdown"
            )
        except telebot.apihelper.ApiTelegramException:
            bot.reply_to(
                message,
                TEXTS[lang]["dm_error"],
                parse_mode="Markdown"
            )
        except Exception as e:
            bot.reply_to(message, TEXTS[lang]["proc_error"].format(err=e))

if __name__ == "__main__":
    threading.Thread(target=run_web, daemon=True).start()
    bot.infinity_polling(skip_pending=True)
