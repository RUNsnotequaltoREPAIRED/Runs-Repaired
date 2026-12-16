import tensorflow as tf

input_data = tf.random.uniform(shape=(32, 100))
config = {'class_name': 'Dense', 'config': {'units': 32, 'activation': 'relu', 'kernel_initializer': {'class_name': 'VarianceScaling', 'config': {'scale': 1.0, 'mode': 'fan_avg', 'distribution': 'uniform'}}, 'bias_initializer': {'class_name': 'Zeros', 'config': {}}}}
dense_layer = tf.keras.layers.deserialize(config, custom_objects={'Dense': tf.keras.layers.Dense, 'VarianceScaling': tf.keras.initializers.VarianceScaling, 'Zeros': tf.keras.initializers.Zeros})
print(dense_layer)