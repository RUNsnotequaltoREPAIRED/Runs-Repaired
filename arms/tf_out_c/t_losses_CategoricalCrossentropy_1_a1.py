"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.CategoricalCrossentropy
tf.losses.CategoricalCrossentropy(from_logits=False,label_smoothing=0.0,axis=-1,reduction=losses_utils.ReductionV2.AUTO,name='categorical_crossentropy')
"""
tf.__version__
y_true = np.random.randint(0, 2, size=(5, 10))
y_pred = np.random.randn(5, 10)
loss = tf.losses.CategoricalCrossentropy(from_logits=False, label_smoothing=0.0, axis=-1, name='categorical_crossentropy')
loss(y_true, y_pred)