"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.BinaryCrossentropy
tf.losses.BinaryCrossentropy(from_logits=False,label_smoothing=0.0,axis=-1,reduction=losses_utils.ReductionV2.AUTO,name='binary_crossentropy')
"""
y_true = tf.constant([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=tf.float32)
y_pred = tf.constant([[0.9, 0.05, 0.05], [0.05, 0.89, 0.06], [0.05, 0.01, 0.94]], dtype=tf.float32)
loss = tf.losses.BinaryCrossentropy(from_logits=False, label_smoothing=0.0, axis=-1, name='binary_crossentropy')
result = loss(y_true, y_pred)