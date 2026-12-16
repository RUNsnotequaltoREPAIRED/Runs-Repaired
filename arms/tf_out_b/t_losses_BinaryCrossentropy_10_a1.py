"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.BinaryCrossentropy
tf.losses.BinaryCrossentropy(from_logits=False,label_smoothing=0.0,axis=-1,reduction=losses_utils.ReductionV2.AUTO,name='binary_crossentropy')
"""
x = np.random.randn(100)
y = np.random.randn(100)
loss = tf.losses.BinaryCrossentropy(from_logits=False, label_smoothing=0.0, axis=-1, name='binary_crossentropy')
loss_value = loss(x, y)
'\nTask 4: Call the API tf.losses.Reduction.SUM_OVER_BATCH_SIZE\ntf.losses.Reduction.SUM_OVER_BATCH_SIZE\n'