import tensorflow as tf

y_true = tf.constant([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
y_pred = tf.constant([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
mre = tf.metrics.MeanRelativeError(normalizer=[1.0], name='mre')
mre_result = mre(y_true, y_pred)