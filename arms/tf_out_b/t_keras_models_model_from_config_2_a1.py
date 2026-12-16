"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.models.model_from_config
tf.keras.models.model_from_config(config,custom_objects=None)
"""
input_data = tf.random.uniform(shape=[2, 3], dtype=tf.float32)
config = {'class_name': 'Dense', 'config': {'activation': 'relu', 'units': 3, 'use_bias': True, 'kernel_initializer': {'class_name': 'VarianceScaling', 'config': {'scale': 1.0, 'mode': 'fan_avg', 'distribution': 'uniform', 'seed': None}}, 'bias_initializer': {'class_name': 'Zeros', 'config': {}}, 'kernel_regularizer': None, 'bias_regularizer': None, 'activity_regularizer': None, 'kernel_constraint': None, 'bias_constraint': None}}
model = tf.keras.models.model_from_json(config)