import tensorflow as tf

config = {'class_name': 'Adam', 'config': {'learning_rate': 0.001, 'beta_1': 0.9, 'beta_2': 0.999, 'epsilon': 1e-07, 'amsgrad': False, 'name': 'Adam', 'decay': 0.0, 'clipnorm': 1.0}}
optimizer = tf.keras.optimizers.deserialize(config)
print(optimizer)