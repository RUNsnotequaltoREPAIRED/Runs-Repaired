"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.deserialize
tf.losses.deserialize(name,custom_objects=None)
"""
input_data = np.random.random((4, 2))
output_data = np.random.random((4, 1))
loss_object = tf.losses.MeanSquaredError()(output_data, input_data)
loss_object = tf.losses.deserialize({'class_name': 'MeanSquaredError', 'config': {'reduction': 'none'}})