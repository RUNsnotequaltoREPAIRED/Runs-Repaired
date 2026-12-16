# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform(shape=(32, 100))

# Task 3: Call the API tf.keras.layers.deserialize
config = {'class_name': 'Dense', 'config': {'units': 32, 'activation': 'relu', 'kernel_initializer': {'class_name': 'VarianceScaling', 'config': {'scale': 1.0, 'mode': 'fan_avg', 'distribution': 'uniform'}}, 'bias_initializer': {'class_name': 'Zeros', 'config': {}}}}
dense_layer = tf.keras.layers.deserialize(config)
print(dense_layer)