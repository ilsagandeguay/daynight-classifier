
import tensorflow as tf
import pickle

# Memuat model
model = tf.keras.models.load_model(
    'day_night_model.h5'
)

print("Model berhasil dimuat!")
model.summary()

# Memuat scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

print("Scaler berhasil dimuat!")
print("Jumlah fitur scaler:", scaler.n_features_in_)
