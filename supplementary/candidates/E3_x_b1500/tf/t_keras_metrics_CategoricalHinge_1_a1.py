import tensorflow as tf

y_true = tf.constant([[0, 1, 0], [0, 0, 1]])
y_pred = tf.constant([[0.6, 0.4, 0.1], [0.4, 0.6, 0.1]])
cat_hinge = tf.keras.metrics.CategoricalHinge(name='categorical_hinge', dtype=None)
cat_hinge.update_state(y_true, y_pred)
cat_hinge.reset_state()