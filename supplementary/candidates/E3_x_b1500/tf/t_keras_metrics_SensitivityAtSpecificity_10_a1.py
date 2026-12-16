import tensorflow as tf

# Task 2: Generate input data
y_true = [0, 0, 1, 1]
y_pred = [0, 1, 0, 1]

# Task 3: Call the API tf.keras.metrics.SensitivityAtSpecificity
sensitivity_at_specificity = tf.keras.metrics.SensitivityAtSpecificity(specificity=0.5)
sensitivity_at_specificity.update_state(y_true, y_pred)
sensitivity_at_specificity.reset_state()

sensitivity_at_specificity = tf.keras.metrics.SensitivityAtSpecificity(specificity=0.5, num_thresholds=3)
sensitivity_at_specificity.update_state(y_true, y_pred)
sensitivity_at_specificity.reset_state()