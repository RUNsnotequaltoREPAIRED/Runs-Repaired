import tensorflow as tf

"\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.keras.metrics.BinaryCrossentropy\ntf.keras.metrics.BinaryCrossentropy(name='binary_crossentropy',dtype=None,from_logits=False,label_smoothing=0)\n"
input_data = tf.random.uniform(shape=(3, 3))
loss = tf.keras.metrics.BinaryCrossentropy(from_logits=True)
loss.update_state(y_true=input_data, y_pred=input_data)
loss.reset_state()