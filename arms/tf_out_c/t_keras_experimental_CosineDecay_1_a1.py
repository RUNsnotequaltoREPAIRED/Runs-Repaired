"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.experimental.CosineDecay
tf.keras.experimental.CosineDecay(initial_learning_rate,decay_steps,alpha=0.0,name=None)
"""
x = tf.range(10)
lr_schedule = tf.keras.optimizers.schedules.CosineDecay(initial_learning_rate=1.0, decay_steps=5)
for i in range(10):
    print(lr_schedule(i))