"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.models.model_from_config
tf.keras.models.model_from_config(config,custom_objects=None)
"""
input_data = tf.random.uniform(shape=[1, 3])
config = {'class_name': 'Dense', 'config': {'kernel_initializer': {'class_name': 'Zeros', 'config': {}}, 'bias_initializer': {'class_name': 'Zeros', 'config': {}}, 'units': 1, 'activation': 'linear'}}
model = tf.keras.models.model_from_json(config)