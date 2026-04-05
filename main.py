import cv2
import mediapipe as mp
import numpy as np
import math

# --- AYARLAR ---
# Şeffaf arka planlı bir gözlük PNG'si kullanmalısın.
# Dosya yolunu buraya yaz.
GOZLUK_IMAGE_PATH = 'gozluk.png' 

def overlay_transparent(background, overlay, x, y):
    """
    Şeffaf (Alpha kanallı) bir PNG'yi arka plan görüntüsüne yapıştırır.
    """
    background_width = background.shape[1]
    background_height = background.shape[0]

    if x >= background_width or y >= background_height:
        return background

    # PNG'nin boyutlarını al
    h, w = overlay.shape[0], overlay.shape[1]

    # Eğer görüntü ekranın dışına taşıyorsa kırp
    if x + w > background_width:
        w = background_width - x
        overlay = overlay[:, :w]
    if y + h > background_height:
        h = background_height - y
        overlay = overlay[:h]
    if x < 0:
        w = w + x
        overlay = overlay[:, -x:]
        x = 0
    if y < 0:
        h = h + y
        overlay = overlay[-h:]
        y = 0

    if w <= 0 or h <= 0:
        return background

    # Sadece RGB kanallarını ve Alpha (şeffaflık) kanalını ayır
    overlay_image = overlay[..., :3]
    mask = overlay[..., 3:] / 255.0

    # Arka planın ilgili bölgesini al
    background_roi = background[y:y+h, x:x+w]

    # Karıştırma işlemi (Alpha Blending)
    # (ArkaPlan * (1 - Maske)) + (ÖnPlan * Maske)
    composite = (background_roi * (1 - mask) + overlay_image * mask).astype(np.uint8)

    # Sonucu orijinal görüntüye yaz
    background[y:y+h, x:x+w] = composite
    return background

def rotate_image(image, angle):
    """Görüntüyü merkezinden belirli bir açıda döndürür."""
    row, col = image.shape[:2]
    center = tuple(np.array([row, col]) / 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    # Şeffaf arka planı korumak için borderValue'ya 4. kanal (Alpha) ekliyoruz (0,0,0,0)
    new_image = cv2.warpAffine(image, rot_mat, (col, row), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
    return new_image

# --- ANA PROGRAM ---

# 1. Gözlük görselini yükle (UNCHANGED şeffaflık kanalı için önemli)
try:
    imgGozluk = cv2.imread(GOZLUK_IMAGE_PATH, cv2.IMREAD_UNCHANGED)
    if imgGozluk is None:
        raise FileNotFoundError
except FileNotFoundError:
    print(f"Hata: Gözlük dosyası bulunamadı! Lütfen '{GOZLUK_IMAGE_PATH}' dosyasını kontrol edin.")
    exit()

# 2. MediaPipe Face Mesh modelini başlat
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # MediaPipe RGB görüntü ister
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            ih, iw, _ = frame.shape

            # MediaPipe 468 nokta döner. Gözlük için önemli landmark indexleri:
            # 130: Sağ göz dış köşe, 359: Sol göz dış köşe
            # Not: MediaPipe'ta 'sağ' ve 'sol' kameraya göredir (bize göre ters).
            
            p_sag = face_landmarks.landmark[130] # Kameraya göre sağ
            p_sol = face_landmarks.landmark[359] # Kameraya göre sol

            # Koordinatları piksele çevir
            x_sag, y_sag = int(p_sag.x * iw), int(p_sag.y * ih)
            x_sol, y_sol = int(p_sol.x * iw), int(p_sol.y * ih)

            # --- 1. Gözlük Genişliğini Hesapla ---
            # İki göz arasındaki mesafeyi bul
            goz_mesafesi = math.sqrt((x_sol - x_sag)**2 + (y_sol - y_sag)**2)
            # Gözlüğü yüzden biraz daha geniş yapalım
            gozluk_genislik = int(goz_mesafesi * 2.2) 

            # --- 2. Gözlük Açısını Hesapla (Eğim) ---
            dy = y_sol - y_sag
            dx = x_sol - x_sag
            # Radyanı dereceye çevir
            aci = math.degrees(math.atan2(dy, dx)) 

            # --- 3. Gözlüğü Yeniden Boyutlandır ve Döndür ---
            # Orijinal gözlüğün en/boy oranını koru
            aspect_ratio = imgGozluk.shape[0] / imgGozluk.shape[1]
            gozluk_yukseklik = int(gozluk_genislik * aspect_ratio)

            if gozluk_genislik > 0 and gozluk_yukseklik > 0:
                # Önce boyutu ayarla
                imgGozlukResized = cv2.resize(imgGozluk, (gozluk_genislik, gozluk_yukseklik))
                # Sonra kafanın açısına göre döndür
                imgGozlukRotated = rotate_image(imgGozlukResized, -aci) # Saat yönünün tersi için eksi

                # --- 4. Gözlüğü Yerleştir ---
                # Gözlüğün merkezini, gözlerin orta noktasına denk getir
                orta_x = int((x_sag + x_sol) / 2)
                orta_y = int((y_sag + y_sol) / 2)

                # Gözlüğün sol üst köşesinin koordinatlarını hesapla
                top_left_x = orta_x - int(gozluk_genislik / 2)
                top_left_y = orta_y - int(gozluk_yukseklik / 2)

                # Şeffaf yapıştırma fonksiyonunu çağır
                frame = overlay_transparent(frame, imgGozlukRotated, top_left_x, top_left_y)

    cv2.imshow("MediaPipe Gercekci Gozluk", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
face_mesh.close()
