import cv2
import numpy as np
import os
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.layers import Input, Flatten, Dense, Dropout
from tensorflow.keras.models import Model

# Khởi tạo camera
cap = cv2.VideoCapture(0)

# 1. Tái tạo lại kiến trúc mạng từ file train.py để tránh lỗi version
def get_model():
    model_vgg16_conv = VGG16(weights=None, include_top=False)

    input_layer = Input(shape=(128, 128, 3), name='image_input')
    output_vgg16_conv = model_vgg16_conv(input_layer)

    x = Flatten(name='flatten')(output_vgg16_conv)
    x = Dense(4096, activation='relu', name='fc1')(x)
    x = Dropout(0.5)(x)
    x = Dense(4096, activation='relu', name='fc2')(x)
    x = Dropout(0.5)(x)
    x = Dense(1, activation='sigmoid', name='predictions')(x)

    my_model = Model(inputs=input_layer, outputs=x)
    return my_model

print("Đang khởi tạo cấu trúc mạng VGG16...")
my_model = get_model()

weights_path = "weights-27-0.90.h5"
print(f"Đang tải trọng số từ {weights_path}...")

if os.path.exists(weights_path):
    try:
        my_model.load_weights(weights_path)
        print("Tải trọng số thành công!")
    except Exception as e:
        print(f"Lỗi khi tải trọng số: {e}")
        exit()
else:
    print(f"Không tìm thấy file {weights_path}.")
    print("Vui lòng kiểm tra lại xem file đã nằm cùng thư mục với test.py chưa.")
    exit()

# Vòng lặp camera
while True:
    # Đọc khung hình từ camera
    ret, image_org = cap.read()
    if not ret:
        continue

    # Thu nhỏ ảnh gốc để hiển thị trên màn hình cho nhẹ
    image_org = cv2.resize(image_org, dsize=None, fx=0.5, fy=0.5)

    # Tiền xử lý ảnh để đưa vào model dự đoán
    image = image_org.copy()
    image = cv2.resize(image, dsize=(128, 128))
    image = image.astype('float32') / 255.0  # Chuẩn hóa về [0, 1]

    # Chuyển thành tensor có shape (1, 128, 128, 3)
    image = np.expand_dims(image, axis=0)

    # Predict (thêm verbose=0 để console không bị spam log)
    predict = my_model.predict(image, verbose=0)
    prediction = predict[0][0]

    # Phân loại nhãn dán VÀ tính toán độ tự tin hiển thị
    if prediction >= 0.5:
        label = "dog"
        color = (0, 255, 0)  # Xanh lá cho chó
        confidence = prediction # Xác suất là chó
    else:
        label = "cat"
        color = (0, 0, 255)  # Đỏ cho mèo
        confidence = 1.0 - prediction # Xác suất là mèo

    # Thiết lập thông số font chữ
    font = cv2.FONT_HERSHEY_SIMPLEX
    org = (50, 50)
    fontScale = 1.2
    thickness = 2

    # Hiển thị nhãn và tỷ lệ ĐỘ TỰ TIN trực tiếp lên màn hình
    display_text = f"{label} ({confidence:.2f})"
    cv2.putText(image_org, display_text, org, font, fontScale, color,thickness, cv2.LINE_AA)

    # Hiển thị cửa sổ
    cv2.imshow("Picture", image_org)

    # Nhấn phím 'q' để thoát vòng lặp
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Giải phóng tài nguyên camera và đóng cửa sổ
cap.release()
cv2.destroyAllWindows()