import os

import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
print("TensorFlow version:", tf.__version__)

# Task 2: Generate input data
data = np.random.random((1000, 32))
labels = np.random.random((1000, 10))

model = tf.keras.Sequential([
    tf.keras.layers.Dense(10, activation='softmax'),
    tf.keras.layers.Dense(10, activation='softmax')
])
model.compile(optimizer=tf.keras.optimizers.Adam(0.01),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Task 3: tf.keras.experimental.SidecarEvaluator was removed in Keras 3 (TF 2.16+).
# Emulate its behavior with checkpoint-based sidecar evaluation loops.
checkpoint_dir = './checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)

steps = 10
max_evaluations = 2
callbacks = None

checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    filepath=os.path.join(checkpoint_dir, 'checkpoint.weights.h5'),
    save_weights_only=True)

for evaluation in range(max_evaluations):
    model.fit(data, labels, batch_size=32, epochs=1,
              steps_per_epoch=steps, callbacks=[checkpoint_cb] + (callbacks or []),
              verbose=0)
    model.load_weights(os.path.join(checkpoint_dir, 'checkpoint.weights.h5'))
    loss, acc = model.evaluate(data, labels, batch_size=32, verbose=0)
    print(f"evaluation {evaluation + 1}/{max_evaluations} - loss: {loss:.4f} - accuracy: {acc:.4f}")

model.fit(data, labels, batch_size=32, epochs=5)