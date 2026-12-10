import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Input
from tensorflow.keras.utils import to_categorical

# ---------- 1. Load data ----------
(x_train, y_train), (x_test, y_test) = mnist.load_data()
print("Train shape:", x_train.shape)   # (60000, 28, 28)

# ---------- 2. Preprocess ----------
x_train = x_train / 255.0              # scale pixels from 0-255 to 0-1
x_test = x_test / 255.0

y_train = to_categorical(y_train, 10)  # one-hot encode labels (0-9)
y_test = to_categorical(y_test, 10)

# ---------- 3. Build the RNN ----------
# Each image = 28 time steps (rows), each with 28 features (pixels per row)
model = Sequential([
    Input(shape=(28, 28)),
    SimpleRNN(128, activation="tanh"),   # hidden state size = 128
    Dense(10, activation="softmax")      # 10 classes (digits 0-9)
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# ---------- 4. Train ----------
history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)

# ---------- 5. Evaluate ----------
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {acc:.4f}")

# ---------- 6. Predict one image ----------
idx = 0
pred = model.predict(x_test[idx:idx+1])
print("Predicted digit:", np.argmax(pred))
print("Actual digit:   ", np.argmax(y_test[idx]))

plt.imshow(x_test[idx], cmap="gray")
plt.title(f"Predicted: {np.argmax(pred)}")
plt.axis("off")
plt.show()