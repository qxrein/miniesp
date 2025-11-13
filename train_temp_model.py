import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ----- Generate Synthetic Training Data -----
np.random.seed(42)

# Simulate temperature pairs (temp1, temp2)
temp1 = np.random.uniform(20, 35, 5000)
temp2 = temp1 + np.random.uniform(-1.5, 1.5, 5000)
X = np.vstack((temp1, temp2)).T

# Label classes based on change
y = []
for t1, t2 in X:
    diff = t2 - t1
    if diff > 0.2:
        y.append(0)  # UP
    elif diff < -0.2:
        y.append(2)  # DOWN
    else:
        y.append(1)  # STABLE
y = np.array(y)

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ----- Define a Tiny Neural Network -----
model = keras.Sequential([
    keras.layers.Input(shape=(2,)),
    keras.layers.Dense(8, activation='relu'),
    keras.layers.Dense(6, activation='relu'),
    keras.layers.Dense(3, activation='softmax')  # 3 classes
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ----- Train -----
history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50, verbose=1)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print(f"\n✅ Test accuracy: {acc*100:.2f}%")

# Plot training
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.legend()
plt.title("Accuracy")
plt.show()

# ----- Export to TensorFlow Lite -----
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("temp_direction_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Saved model as temp_direction_model.tflite")

# Save scaler mean/std for use in ESP8266 normalization
print("Scaler mean:", scaler.mean_)
print("Scaler scale:", scaler.scale_)
