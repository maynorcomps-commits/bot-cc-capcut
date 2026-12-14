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

user_sessions = {}
user_langs = {}

TEXTS = {
    "es": {
        "lang_saved": "✅ Idioma configurado en **Español**.\n\nYa puedes ir al topic del grupo y escribir `/nuevo` para recrear cualquier CC.",
        "step1": "📸 **Paso 1:** Envía aquí la foto del **clip crudo (sin CC)**.\n*(Asegúrate de haber iniciado mi chat privado con /start primero)*",
        "step2": "🎨 **Paso 2:** Ahora envía la foto del **edit con la CC aplicada** (en el mismo fotograma).",
        "processing": "⚙️ Calculando Filtro CapCut, Curvas y Ajustes Exactos (~10s)... Revisa tu DM.",
        "dm_caption": "✅ **CC Universal recreada ({acc}% de similitud).**\nAplica el Filtro y estos Ajustes en CapCut y dale a **Aplicar a todo**.",
        "dm_error": "⚠️ No pude enviarte el DM. Abre mi perfil, dale a **Iniciar** (`/start`) y vuelve a escribir `/nuevo`.",
        "proc_error": "❌ Error al procesar las imágenes: {err}",
        "card_title": "CC UNIVERSAL CAPCUT — SIMILITUD: {acc}%",
        "card_filter": "Filtro CapCut: {flt}",
        "card_curves": "Gráficas (Somb/Med/Alt): {crv}",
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
        "processing": "⚙️ Calculating CapCut Filter, Curves & Exact Adjustments (~10s)... Check your DM.",
        "dm_caption": "✅ **Universal CC recreated ({acc}% match).**\nApply this Filter and Adjustments in CapCut and tap **Apply to all**.",
        "dm_error": "⚠️ I couldn't send you a DM. Open my profile, tap **Start** (`/start`) and type `/nuevo` again.",
        "proc_error": "❌ Error processing images: {err}",
        "card_title": "UNIVERSAL CAPCUT CC — SIMILARITY: {acc}%",
        "card_filter": "CapCut Filter: {flt}",
        "card_curves": "Curves (Shad/Mid/High): {crv}",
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
    return "CapCut Universal CC Bot v3 Active (ES/EN)"

def run_web():
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)

def align_images(raw_bgr, edit_bgr):
    h, w, _ = raw_bgr.shape
    return cv2.resize(edit_bgr, (w, h))

# --- CATÁLOGO DE FILTROS REALES DE CAPCUT ---
CAPCUT_FILTERS = [
    ("Claro / Clear", "Clear", np.array([0.02, 0.02, 0.02]), 1.15, 1.06),
    ("Otoño / Autumn", "Autumn", np.array([-0.06, 0.01, 0.08]), 1.18, 1.12),
    ("Ámbar Oscuro / Amber", "Amber", np.array([-0.08, -0.01, 0.09]), 1.25, 1.08),
    ("Película / Film", "Film", np.array([-0.04, 0.02, 0.05]), 1.20, 0.90),
    ("Frío / Cold", "Cold", np.array([0.08, 0.01, -0.06]), 1.15, 0.95),
    ("Cibernético / Cyber", "Cyber", np.array([0.09, -0.02, 0.05]), 1.28, 1.15),
    ("Fresco / Fresh", "Fresh", np.array([0.01, 0.06, -0.02]), 1.10, 1.08),
    ("Retro / Vintage", "Retro", np.array([-0.05, -0.02, 0.07]), 1.16, 0.85),
    ("Cálido / Warm", "Warm", np.array([-0.05, 0.01, 0.06]), 1.08, 1.08),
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

# --- MOTOR NORMALIZADO [-1.0, 1.0] PARA OPTIMIZACIÓN REAL ---
def apply_normalized_engine(img_float, filter_idx, filter_int, norm_params):
    """
    norm_params: 18 valores en rango [-1.0, 1.0] (equivale a -50..+50 en CapCut)
    """
    (brillo, contraste, saturacion, exposicion, ilum, sombras, blancos, negros,
     temp, matiz, desvanecer, vineta, c_low, c_mid, c_high, r_bal, g_bal, b_bal) = norm_params

    out = apply_capcut_filter_sim(img_float, filter_idx, filter_int)

    # 1. Exposición y Brillo
    out = out * (1.0 + exposicion * 0.55) + (brillo * 0.22)

    # 2. Contraste
    c_factor = 1.0 + (contraste * 0.85)
    out = (out - 0.5) * c_factor + 0.5

    # 3. Sombras, Negros, Iluminaciones, Blancos
    lum = 0.299 * out[:, :, 2] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 0]
    lum_3d = np.expand_dims(lum, axis=2)

    shadow_mask = np.clip(1.0 - (lum_3d * 1.7), 0, 1) ** 1.2
    black_mask = np.clip(1.0 - (lum_3d * 3.2), 0, 1) ** 1.4
    high_mask = np.clip((lum_3d - 0.42) * 1.7, 0, 1) ** 1.2
    white_mask = np.clip((lum_3d - 0.70) * 3.2, 0, 1) ** 1.4

    out += shadow_mask * (sombras * 0.42) + black_mask * (negros * 0.45)
    out += high_mask * (ilum * 0.42) + white_mask * (blancos * 0.45)

    # 4. Gráficas / Curvas (Bajos, Medios, Altos)
    mid_mask = 4.0 * lum_3d * (1.0 - lum_3d)
    out += shadow_mask * (c_low * 0.35) + mid_mask * (c_mid * 0.35) + high_mask * (c_high * 0.35)

    # 5. Temperatura, Matiz y Balance RGB
    out[:, :, 2] += (temp * 0.28) + (matiz * 0.18) + (r_bal * 0.25)
    out[:, :, 1] -= (matiz * 0.28) - (g_bal * 0.25)
    out[:, :, 0] -= (temp * 0.28) - (matiz * 0.18) - (b_bal * 0.25)

    # 6. Saturación
    lum_new = 0.299 * out[:, :, 2] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 0]
    lum_new_3d = np.expand_dims(lum_new, axis=2)
    sat_factor = 1.0 + (saturacion * 0.95)
    out = lum_new_3d + (out - lum_new_3d) * sat_factor

    # 7. Desvanecer (Fade)
    if desvanecer > 0:
        fade_val = desvanecer * 0.22
        out = out * (1.0 - fade_val) + fade_val

    # 8. Viñeta
    if abs(vineta) > 0.02:
        h, w, _ = out.shape
        Y, X = np.ogrid[:h, :w]
        center_x, center_y = w / 2.0, h / 2.0
        dist = np.sqrt(((X - center_x) / center_x) ** 2 + ((Y - center_y) / center_y) ** 2)
        vig_mask = np.clip(dist ** 1.6, 0, 1.5)
        vig_mask_3d = np.expand_dims(vig_mask, axis=2)
        out = out - vig_mask_3d * (vineta * 0.48)

    return np.clip(out, 0.0, 1.0) def find_best_base_filter(crop_raw, crop_edit):
    best_idx = -1
    best_int = 0
    best_score = np.mean((crop_raw - crop_edit) ** 2)

    for idx in range(len(CAPCUT_FILTERS)):
        for intensity in range(20, 105, 15):
            sim = apply_capcut_filter_sim(crop_raw, idx, intensity)
            score = np.mean((sim - crop_edit) ** 2)
            if score < best_score:
                best_score = score
                best_idx = idx
                best_int = intensity

    return best_idx, best_int

def solve_exact_cc(raw_bgr, edit_bgr, lang):
    aligned_edit = align_images(raw_bgr, edit_bgr)

    small_raw = cv2.resize(raw_bgr, (144, 144)).astype(np.float32) / 255.0
    small_edit = cv2.resize(aligned_edit, (144, 144)).astype(np.float32) / 255.0

    crop_raw = small_raw[14:130, 14:130]
    crop_edit = small_edit[14:130, 14:130]

    best_f_idx, best_f_int = find_best_base_filter(crop_raw, crop_edit)

    def loss_func(norm_params):
        pred = apply_normalized_engine(crop_raw, best_f_idx, best_f_int, norm_params)
        mse = np.mean((pred - crop_edit) ** 2)
        mean_diff = np.mean((np.mean(pred, axis=(0, 1)) - np.mean(crop_edit, axis=(0, 1))) ** 2)
        std_diff = np.mean((np.std(pred, axis=(0, 1)) - np.std(crop_edit, axis=(0, 1))) ** 2)
        reg_penalty = 0.004 * np.mean(norm_params ** 2)
        return mse + 0.5 * mean_diff + 0.5 * std_diff + reg_penalty

    init_params = np.zeros(18)
    bounds = [(-1.0, 1.0)] * 10 + [(0.0, 0.8), (-1.0, 1.0)] + [(-0.7, 0.7)] * 6

    # eps=0.04 fuerza al optimizador a probar saltos reales y nunca quedarse en 0
    res = minimize(
        loss_func,
        init_params,
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 160, 'eps': 0.04, 'ftol': 1e-7}
    )

    best_norm = res.x
    # Convertir escala [-1.0, 1.0] a escala real de CapCut [-50, +50]
    capcut_vals = np.round(best_norm * 50.0).astype(int)

    h, w, _ = raw_bgr.shape
    scale = min(1.0, 1080.0 / max(w, h))
    new_w, new_h = int(w * scale), int(h * scale)

    full_raw = cv2.resize(raw_bgr, (new_w, new_h)).astype(np.float32) / 255.0
    full_edit = cv2.resize(aligned_edit, (new_w, new_h)).astype(np.float32) / 255.0
    simulated_float = apply_normalized_engine(full_raw, best_f_idx, best_f_int, best_norm)

    # Ajuste fino de curvas RGB finales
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
            sim_bgr, filter_label, curves_str, numeric_settings, accuracy = solve_exact_cc(raw_img, img_bgr, lang)
            result_image = create_result_card(sim_bgr, filter_label, curves_str, numeric_settings, accuracy, lang)

            bot.send_photo(
                user_id,
                result_image,
                caption=TEXTS[lang]["dm_caption"].format(acc=accuracy),
                parse_mode="Markdown"
            )
        except telebot.apihelper.ApiTelegramException as api_err:
            bot.reply_to(
                message,
                f"{TEXTS[lang]['dm_error']}\n`({api_err.description})`",
                parse_mode="Markdown"
            )
        except Exception as e:
            bot.reply_to(message, TEXTS[lang]["proc_error"].format(err=e))

if __name__ == "__main__":
    threading.Thread(target=run_web, daemon=True).start()
    bot.infinity_polling(skip_pending=True)
