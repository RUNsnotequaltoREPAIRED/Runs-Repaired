"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.experimental.CosineDecayRestarts
tf.keras.experimental.CosineDecayRestarts(initial_learning_rate,first_decay_steps,t_mul=2.0,m_mul=1.0,alpha=0.0,name=None)
"""
initial_learning_rate = 0.1
batch_size = 8
epochs = 10
lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(initial_learning_rate, first_decay_steps=10, t_mul=2.0, m_mul=1.0, alpha=0.0)
x = np.linspace(0, 100, batch_size)
y = x * 3 + np.random.randn(batch_size) * 10
model = tf.keras.models.Sequential([tf.keras.layers.Dense(1, input_shape=(1,))])