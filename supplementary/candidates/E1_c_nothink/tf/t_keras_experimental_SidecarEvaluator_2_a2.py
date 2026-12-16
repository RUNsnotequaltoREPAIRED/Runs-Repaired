# Task 1: import TensorFlow
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
data = np.random.random((1000, 32))
labels = np.random.random((1000, 10))

model = tf.keras.Sequential([
    tf.keras.layers.Dense(10, activation='softmax'),
    tf.keras.layers.Dense(10, activation='softmax')
])
model.compile(
    optimizer=tf.keras.optimizers.Adam(0.01),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Task 3: Call the API tf.keras.experimental.SidecarEvaluator
# Signature: SidecarEvaluator(model, data, checkpoint_dir, steps=None,
#                             max_evaluations=None, callbacks=None)
# 'labels' was passed as the checkpoint_dir argument; provide a checkpoint dir.
import tempfile
checkpoint_dir = tempfile.mkdtemp()

sidecar = tf.keras.experimental.SidecarEvaluator(
    model,
    (data, labels),
    checkpoint_dir,
    steps=10,
    max_evaluations=2,
    callbacks=None
)

model.fit(data, labels, batch_size=32, epochs=5)