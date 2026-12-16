# Task 1: import TensorFlow
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
initial_learning_rate = 0.1
batch_size = 8
epochs = 10

# Task 3: Call the API CosineDecayRestarts
# (moved from tf.keras.experimental to tf.keras.optimizers.schedules)
lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
    initial_learning_rate,
    first_decay_steps=10,
    t_mul=2.0,
    m_mul=1.0,
    alpha=0.0,
    name=None,
)

x = np.linspace(0, 100, batch_size)
y = ((x * 3) + (np.random.randn(batch_size) * 10))

model = tf.keras.models.Sequential([tf.keras.layers.Dense(1, input_shape=(1,))])
model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=lr_schedule),
    loss="mse",
)
model.fit(x, y, batch_size=batch_size, epochs=epochs)
print("Script completed successfully.")