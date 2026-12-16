"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.losses.CategoricalCrossentropy
"""
import numpy as np
import tensorflow as tf

print(tf.__version__)

y_true = np.random.randint(0, 2, size=(5, 10))
y_pred = np.random.randn(5, 10)

loss = tf.losses.CategoricalCrossentropy(
    from_logits=False,
    label_smoothing=0.0,
    axis=-1,
    reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='categorical_crossentropy'
)
print(loss(y_true, y_pred))