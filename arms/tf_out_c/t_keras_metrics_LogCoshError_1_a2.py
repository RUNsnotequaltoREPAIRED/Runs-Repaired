y_true = [1, 2, 3, 4, 5]
y_pred = [1, 2, 3, 4, 5]
logcosh = tf.keras.metrics.LogCoshError(name='logcosh', dtype=tf.float32)
logcosh.update_state(y_true, y_pred)
logcosh.reset_states()