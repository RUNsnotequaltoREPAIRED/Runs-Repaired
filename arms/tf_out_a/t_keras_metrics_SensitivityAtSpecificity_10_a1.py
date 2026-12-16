import tensorflow as tf

"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.SensitivityAtSpecificity
tf.keras.metrics.SensitivityAtSpecificity(specificity, num_thresholds=200, class_id=None, name=None, dtype=None)
"""
sensitivity_at_specificity = tf.keras.metrics.SensitivityAtSpecificity(specificity=0.5)
sensitivity_at_specificity.update_state([0, 0, 1, 1], [0, 1, 0, 1])
sensitivity_at_specificity.reset_state()

sensitivity_at_specificity = tf.keras.metrics.SensitivityAtSpecificity(specificity=0.5, num_thresholds=3)
sensitivity_at_specificity.update_state([0, 0, 1, 1], [0, 1, 0, 1])
sensitivity_at_specificity.reset_state()