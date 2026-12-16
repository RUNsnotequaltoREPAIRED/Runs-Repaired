import numpy as np
import tensorflow as tf
from tensorflow.keras.experimental import SidecarEvaluator

input_data = np.random.random((1000, 32))
targets = np.random.random((1000, 10))
model = tf.keras.Sequential([tf.keras.layers.Dense(10, activation='softmax'), tf.keras.layers.Dense(10, activation='softmax')])
checkpoint_dir = './training_checkpoints'
evaluator = SidecarEvaluator(model, input_data, checkpoint_dir, steps=10, max_evaluations=10)
model.compile(optimizer=tf.keras.optimizers.RMSprop(0.001), loss='categorical_crossentropy', metrics=['accuracy'])
model