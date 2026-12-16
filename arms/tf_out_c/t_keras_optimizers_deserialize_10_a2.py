import tensorflow as tf
'\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.keras.optimizers.deserialize\ntf.keras.optimizers.deserialize(config,custom_objects=None)\n'
config = {'class_name': 'Adam', 'config': {'learning_rate': 0.001, 'beta_1': 0.9, 'beta_2': 0.999, 'epsilon': 1e-07, 'amsgrad': False, 'name': 'Adam', 'decay': 0.0, 'clipnorm': 1.0}}
optimizer = tf.keras.optimizers.deserialize(config)