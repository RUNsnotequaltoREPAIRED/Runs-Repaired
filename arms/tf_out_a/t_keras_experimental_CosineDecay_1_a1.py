import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
x = tf.range(10)

# Task 3: Call the API tf.keras.optimizers.schedules.CosineDecay
# tf.keras.optimizers.schedules.CosineDecay(initial_learning_rate, decay_steps, alpha=0.0, name=None)
lr_schedule = tf.keras.optimizers.schedules.CosineDecay(initial_learning_rate=1.0, decay_steps=5)
for i in range(10):
    print(lr_schedule(i))