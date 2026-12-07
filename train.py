import os
from os import listdir, path
import cv2
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
# Thay LabelBinarizer bằng LabelEncoder để dễ in ra bản đồ ánh xạ nhãn
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# SỬ DỤNG ĐỒNG BỘ TENSORFLOW.KERAS
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.layers import Input, Flatten, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Đường dẫn thư mục ảnh gốc và nơi lưu mô hình
raw_folder = '/content/drive/MyDrive/CNN/data/'
save_dir = '/content/drive/MyDrive/data/'

# Đảm bảo thư mục lưu model tồn tại
if not os.path.exists(save_dir):
    os.makedirs(save_dir)


def save_data(raw_folder=raw_folder):
    dest_size = (128, 128)
    print("Bắt đầu xử lý ảnh.....")

    if not path.exists(raw_folder):
        print(f"Lỗi: Thư mục gốc không tồn tại: {raw_folder}")
        print("Vui lòng kiểm tra lại đường dẫn trong Google Drive của bạn.")
        return

    pixels = []
    labels = []

    for folder in listdir(raw_folder):
        if folder != '.DS_Store':
            print('Đang đọc Folder = ', folder)
            subfolder_path = path.join(raw_folder, folder)
            if not path.isdir(subfolder_path):
                print(f"Cảnh báo: '{subfolder_path}' không phải là thư mục. Bỏ qua.")
                continue
            for file in listdir(subfolder_path):
                if file != '.DS_Store':
                    image_path = path.join(subfolder_path, file)
                    try:
                        img = cv2.imread(image_path)
                        if img is not None:
                            img = cv2.resize(img, dsize=dest_size)
                            pixels.append(img)
                            labels.append(folder)  # Tên thư mục (cat, dog)
                    except Exception as e:
                        print(f"Lỗi đọc file {file}: {e}")

    pixels = np.array(pixels)
    labels = np.array(labels)

    # Dùng LabelEncoder để chuyển chữ (cat, dog) thành số (0, 1)
    encoder = LabelEncoder()
    labels = encoder.fit_transform(labels)

    # In ra bản đồ ánh xạ để bạn tận mắt xác nhận Mèo = 0, Chó = 1
    class_mapping = dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))
    print("\n" + "=" * 50)
    print("BẢN ĐỒ ÁNH XẠ NHÃN DÁN (Rất quan trọng):")
    for class_name, class_id in class_mapping.items():
        print(f" - {class_name.upper()} được gán giá trị = {class_id}")
    print("=" * 50 + "\n")

    with open('pix.data', 'wb') as file:
        pickle.dump((pixels, labels), file)
    print("Đã lưu dữ liệu mảng ảnh và nhãn vào pix.data")


def load_data():
    if not path.exists('pix.data'):
        print("Lỗi: Tệp 'pix.data' không tồn tại.")
        return None, None

    with open('pix.data', 'rb') as file:
        (pixels, labels) = pickle.load(file)

    print("Kích thước tập ảnh (X):", pixels.shape)
    print("Kích thước tập nhãn (Y):", labels.shape)
    return pixels, labels


# =======================================================
# 1. Chuẩn bị dữ liệu
# =======================================================
save_data()
X, Y = load_data()

if X is not None and Y is not None:
    # Chia tập train/test
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=100)

    print("Kích thước X_train:", X_train.shape)
    print("Kích thước Y_train:", Y_train.shape)


    # =======================================================
    # 2. Xây dựng mô hình VGG16 (Phân loại nhị phân - Sigmoid)
    # =======================================================
    def get_model():
        model_vgg16_conv = VGG16(weights='imagenet', include_top=False)

        # Đóng băng các lớp của VGG16
        for layer in model_vgg16_conv.layers:
            layer.trainable = False

        input_layer = Input(shape=(128, 128, 3), name='image_input')
        output_vgg16_conv = model_vgg16_conv(input_layer)

        x = Flatten(name='flatten')(output_vgg16_conv)
        x = Dense(4096, activation='relu', name='fc1')(x)
        x = Dropout(0.5)(x)
        x = Dense(4096, activation='relu', name='fc2')(x)
        x = Dropout(0.5)(x)
        # Sigmoid xuất ra 1 giá trị duy nhất (Xác suất là class mang giá trị 1)
        x = Dense(1, activation='sigmoid', name='predictions')(x)

        my_model = Model(inputs=input_layer, outputs=x)
        my_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

        return my_model


    vggmodel = get_model()
    vggmodel.summary()

    # =======================================================
    # 3. Cấu hình Callback và Data Augmentation
    # =======================================================
    filepath = path.join(save_dir, "weights-{epoch:02d}-{val_accuracy:.2f}.h5")
    checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    callbacks_list = [checkpoint]

    aug = ImageDataGenerator(rotation_range=20, zoom_range=0.1,
                             rescale=1. / 255,
                             width_shift_range=0.1,
                             height_shift_range=0.1,
                             horizontal_flip=True,
                             brightness_range=[0.2, 1.5], fill_mode="nearest")

    # Tập validation chỉ rescale, KHÔNG augmentation
    aug_val = ImageDataGenerator(rescale=1. / 255)

    # =======================================================
    # 4. Bắt đầu huấn luyện
    # =======================================================
    print("Bắt đầu huấn luyện mô hình...")
    vgghist = vggmodel.fit(
        aug.flow(X_train, Y_train, batch_size=64),
        epochs=50,
        validation_data=aug_val.flow(X_test, Y_test, batch_size=len(X_test)),
        callbacks=callbacks_list
    )

    # =======================================================
    # 5. Lưu mô hình và trọng số
    # =======================================================
    final_model_path = path.join(save_dir, 'vggmodel.h5')
    final_weights_path = path.join(save_dir, 'vggmodel_weights.weights.h5')

    vggmodel.save(final_model_path)
    print(f"\nĐã lưu toàn bộ cấu trúc mô hình tại: {final_model_path}")

    vggmodel.save_weights(final_weights_path)
    print(f"Đã lưu riêng file trọng số (weights) tại: {final_weights_path}")

else:
    print("Không thể huấn luyện mô hình vì dữ liệu không được tải thành công.")