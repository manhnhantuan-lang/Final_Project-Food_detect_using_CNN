from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import io
import base64
from PIL import Image
import os
import math
import webbrowser
import threading

app = Flask(__name__)
CORS(app)

# Định nghĩa các lớp tùy chỉnh được dùng khi huấn luyện mô hình trên Colab
@tf.keras.utils.register_keras_serializable()
class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, base_lr=3e-4, total_steps=1000, warmup_steps=100, min_lr=1e-6, **kwargs):
        super().__init__()
        self.base_lr = base_lr
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warmup = tf.cast(self.warmup_steps, tf.float32)
        total = tf.cast(self.total_steps, tf.float32)
        base = tf.cast(self.base_lr, tf.float32)
        min_lr = tf.cast(self.min_lr, tf.float32)

        warmup_lr = base * (step / tf.maximum(warmup, 1.0))
        cos_decay = 0.5 * (1.0 + tf.cos(math.pi * (step - warmup) / tf.maximum(total - warmup, 1.0)))
        cosine_lr = min_lr + (base - min_lr) * cos_decay
        return tf.where(step < warmup, warmup_lr, cosine_lr)

    def get_config(self):
        return {'base_lr': self.base_lr, 'total_steps': self.total_steps, 'warmup_steps': self.warmup_steps, 'min_lr': self.min_lr}

@tf.keras.utils.register_keras_serializable(package="CustomLayers")
class StochasticDepth(tf.keras.layers.Layer):
    def __init__(self, drop_prob=0.0, **kwargs):
        super().__init__(**kwargs)
        self.drop_prob = drop_prob
    def call(self, x, training=None):
        if self.drop_prob == 0.0: return x
        is_training = training if training is not None else False
        keep_prob = 1.0 - self.drop_prob
        shape = (tf.shape(x)[0],) + (1,) * (len(x.shape) - 1)
        random_tensor = tf.random.uniform(shape, dtype=x.dtype)
        random_tensor = tf.floor(random_tensor + keep_prob)
        return tf.cond(tf.cast(is_training, tf.bool), lambda: (x / keep_prob) * random_tensor, lambda: x)
    def compute_output_shape(self, input_shape): return input_shape
    def get_config(self):
        config = super().get_config()
        config.update({'drop_prob': self.drop_prob})
        return config

@tf.keras.utils.register_keras_serializable(package="CustomLayers")
class SpatialAttentionPooling(tf.keras.layers.Layer):
    def call(self, inputs):
        avg_out = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_out = tf.reduce_max(inputs, axis=-1, keepdims=True)
        return tf.concat([avg_out, max_out], axis=-1)
    def compute_output_shape(self, input_shape): return (input_shape[0], input_shape[1], input_shape[2], 2)

@tf.keras.utils.register_keras_serializable()
class CosineClassifier(tf.keras.layers.Layer):
    def __init__(self, num_classes, scale=30.0, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.scale = scale
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], self.num_classes), initializer='he_normal', trainable=True, name='cosine_weights')
        super().build(input_shape)
    def call(self, inputs):
        x_norm = tf.nn.l2_normalize(inputs, axis=1)
        w_norm = tf.nn.l2_normalize(self.W, axis=0)
        return tf.matmul(x_norm, w_norm) * self.scale
    def get_config(self):
        config = super().get_config()
        config.update({'num_classes': self.num_classes, 'scale': self.scale})
        return config

# Tải mô hình nhận diện và danh sách lớp
MODEL_PATH = 'CNN_predict_food.keras'
CLASS_NAMES_FILE = 'class_names.txt'

print("Dang tai mo hinh nhan dien...")
custom_objects = {
    'WarmupCosineDecay': WarmupCosineDecay,
    'StochasticDepth': StochasticDepth,
    'SpatialAttentionPooling': SpatialAttentionPooling,
    'CosineClassifier': CosineClassifier
}
model = tf.keras.models.load_model(MODEL_PATH, custom_objects=custom_objects, compile=False)
print("Da tai mo hinh thanh cong.")

# Đọc danh sách nhãn lớp từ file cấu hình
if os.path.exists(CLASS_NAMES_FILE):
    with open(CLASS_NAMES_FILE, 'r', encoding='utf-8') as f:
        CLASS_NAMES = [line.strip() for line in f.readlines()]
    print(f"Da tai {len(CLASS_NAMES)} lop nhan dien tu file cau hinh.")
else:
    # Danh sách dự phòng nếu thiếu file cấu hình (đầy đủ 16 lớp theo thứ tự bảng chữ cái)
    CLASS_NAMES = [
        'ca_hu_kho', 'canh_cai', 'canh_chua', 'canh_chua_khong_ca',
        'canh_muong', 'com_trang', 'dau_dua_xao_luoc', 'dau_hu_sot_ca',
        'dau_que', 'rau_xao_cu_san', 'rau_xao_lagim', 'suon_nuong',
        'thit_kho_khong_trung', 'thit_kho_trung',
        'trung_chien_khong_thit', 'trung_chien_thit_xay'
    ]
    print(f"Dang su dung danh sach lop mac dinh ({len(CLASS_NAMES)} lop).")

# API nhận diện hình ảnh các ô thức ăn
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if not data or 'images' not in data:
        return jsonify({'error': 'Không tìm thấy dữ liệu ảnh'}), 400

    results = []
    
    for item in data['images']:
        box_name = item.get('box_name')
        img_base64 = item.get('image')
        
        if img_base64:
            try:
                # Xử lý chuỗi ảnh base64 gửi lên từ giao diện
                if ',' in img_base64:
                    img_base64 = img_base64.split(',')[1]
                
                img_data = base64.b64decode(img_base64)
                img = Image.open(io.BytesIO(img_data)).convert('RGB')
                
                # Resize ảnh về kích thước chuẩn đầu vào 224x224
                img = img.resize((224, 224))
                img_array = image.img_to_array(img)
                img_batch = np.expand_dims(img_array, axis=0)
                
                # Thực hiện nhận diện bằng mô hình CNN
                predictions = model.predict(img_batch)[0]
                best_idx = np.argmax(predictions)
                best_class = CLASS_NAMES[best_idx]
                confidence = float(predictions[best_idx])
                
                results.append({
                    'box': box_name,
                    'class_name': best_class,
                    'confidence': confidence
                })
            except Exception as e:
                print(f"Loi khi xu ly o nhan dien {box_name}: {str(e)}")
                results.append({
                    'box': box_name,
                    'class_name': 'error',
                    'confidence': 0.0
                })
                
    return jsonify({'results': results})

# Hàm tự động mở trình duyệt hiển thị giao diện khi chạy máy chủ
def open_browser():
    ui_path = os.path.abspath('UI_food_CNN.html')
    webbrowser.open(f'file:///{ui_path}')

if __name__ == '__main__':
    print("\nMay chu dang chay tai dia chi: http://localhost:5000")
    print("Nhan Ctrl+C de dung may chu.")
    
    # Kích hoạt mở trình duyệt sau khi máy chủ khởi động xong
    threading.Timer(1.5, open_browser).start()
    
    app.run(host='0.0.0.0', port=5000, debug=False)
