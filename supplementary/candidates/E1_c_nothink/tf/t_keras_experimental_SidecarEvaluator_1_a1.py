"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.experimental.SidecarEvaluator
tf.keras.experimental.SidecarEvaluator(model,data,checkpoint_dir,steps=None,max_evaluations=None,callbacks=None)
"""
import tensorflow as tf
import numpy as np

input_data = np.random.random((1000, 32))
targets = np.random.random((1000, 10))
model = tf.keras.Sequential([tf.keras.layers.Dense(10, activation='softmax'), tf.keras.layers.Dense(10, activation='softmax')])
checkpoint_dir = './training_checkpoints'
evaluator = tf.keras.SidecarEvaluator(model, input_data, checkpoint_dir, steps=10, max_evaluations=10)
model.compile(optimizer=tf.keras.optimizers.RMSprop(0.001), loss='categorical_crossentropy', metrics=['accuracy'])
model