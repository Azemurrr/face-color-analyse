import cv2
import numpy as np
import mediapipe as mp

def analyze_face(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Ошибка: изображение не найдено")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    h, w, _ = img.shape


    mp_face = mp.solutions.face_mesh
    with mp_face.FaceMesh(static_image_mode=True) as face_mesh:
        results = face_mesh.process(img_rgb)

    if not results.multi_face_landmarks:
        print("Лицо не найдено")
        return

    landmarks = results.multi_face_landmarks[0].landmark

    
    cheek_points = [234, 454, 93, 323]
    skin_colors_lab = []

    for idx in cheek_points:
        lm = landmarks[idx]
        x, y = int(lm.x * w), int(lm.y * h)
        skin_colors_lab.append(img_lab[y, x])

    avg_lab = np.mean(skin_colors_lab, axis=0)
    L, A, B = avg_lab
    print("Средний цвет кожи (LAB):", avg_lab)

    # 4️⃣ Определяем подтон
    skin_tone = "warm" if B > 135 else "cool"
    print("Подтон:", skin_tone)

    # 5️⃣ Светлота кожи
    if L > 170:
        lightness = "light"
    elif L < 100:
        lightness = "deep"
    else:
        lightness = "medium"
    print("Светлота:", lightness)

    # 6️⃣ Анализ волос (для контраста)
    hair_points = [10, 338]
    hair_colors = []
    for idx in hair_points:
        lm = landmarks[idx]
        x, y = int(lm.x * w), int(lm.y * h)
        hair_colors.append(img_lab[y, x])

    hair_avg = np.mean(hair_colors, axis=0)
    hair_L = hair_avg[0]

    contrast_value = abs(L - hair_L)
    if contrast_value > 80:
        contrast = "high"
    elif contrast_value < 40:
        contrast = "low"
    else:
        contrast = "medium"
    print("Контраст:", contrast)

    # 7 Насыщенность кожи
    std_dev = np.std(skin_colors_lab)
    saturation = "clear" if std_dev > 20 else "soft"
    print("Насыщенность:", saturation)

    # 8 Определение цветотипа
    def detect_color_type(temp, lightness, contrast, saturation):
        if temp == "warm":
            if lightness == "light":
                return "Light Spring"
            if lightness == "deep":
                return "Deep Autumn"
            if saturation == "soft":
                return "Soft Autumn"
            if contrast == "high":
                return "Clear Spring"
            return "Warm Spring"
        if temp == "cool":
            if lightness == "light":
                return "Light Summer"
            if lightness == "deep":
                return "Deep Winter"
            if saturation == "soft":
                return "Soft Summer"
            if contrast == "high":
                return "Clear Winter"
            return "Cool Summer"

    color_type = detect_color_type(skin_tone, lightness, contrast, saturation)
    print("\nВаш цветотип:", color_type)

    # 9 Палитры цветов
    palettes = {
        "Light Spring": {"good": ["#FFDAB9", "#FFFACD", "#FFB6C1"], "bad": ["#000000", "#8B0000"]},
        "Warm Spring": {"good": ["#FFA07A", "#FFD700", "#FF8C00"], "bad": ["#0000FF", "#800080"]},
        "Clear Spring": {"good": ["#FF0000", "#00FF00", "#00FFFF"], "bad": ["#808080"]},
        "Light Summer": {"good": ["#E6E6FA", "#B0C4DE", "#D8BFD8"], "bad": ["#FF4500"]},
        "Soft Summer": {"good": ["#A3B5C3", "#C9ADA7", "#D3D3D3"], "bad": ["#000000", "#FF0000"]},
        "Cool Summer": {"good": ["#4682B4", "#5F9EA0", "#6495ED"], "bad": ["#FFA500"]},
        "Soft Autumn": {"good": ["#A0522D", "#CD853F", "#D2B48C"], "bad": ["#00FFFF"]},
        "Warm Autumn": {"good": ["#FF8C00", "#B8860B", "#8B4513"], "bad": ["#0000FF"]},
        "Deep Autumn": {"good": ["#654321", "#8B0000", "#556B2F"], "bad": ["#ADD8E6"]},
        "Cool Winter": {"good": ["#0000FF", "#4B0082", "#2F4F4F"], "bad": ["#FFA500"]},
        "Clear Winter": {"good": ["#FF0000", "#000000", "#FFFFFF"], "bad": ["#F4A261"]},
        "Deep Winter": {"good": ["#000000", "#8B0000", "#00008B"], "bad": ["#FFD700"]}
    }

    if color_type in palettes:
        print("\nПодходящие цвета:")
        for c in palettes[color_type]["good"]:
            print(c)
        print("\nНе рекомендуются:")
        for c in palettes[color_type]["bad"]:
            print(c)
if __name__ == "__main__":
    analyze_face("images/face.jpg")  