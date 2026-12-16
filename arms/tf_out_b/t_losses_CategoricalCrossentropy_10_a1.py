"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.CategoricalCrossentropy
tf.losses.CategoricalCrossentropy(from_logits=False,label_smoothing=0.0,axis=-1,reduction=losses_utils.ReductionV2.AUTO,name='categorical_crossentropy')
"""
y_true = np.array([[0, 1], [0, 0], [1, 0], [1, 0]])
y_pred = np.array([[0.05, 0.95], [0.1, 0.9], [0.8, 0.2], [0.01, 0.99]])
loss = tf.losses.CategoricalCrossentropy(from_logits=False, label_smoothing=0.0, axis=-1, name='categorical_crossentropy')
loss(y_true, y_pred)