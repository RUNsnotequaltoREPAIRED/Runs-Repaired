import numpy as np
import tensorflow as tf

initial_learning_rate = 0.1
batches_per_epoch = 100
first_decay_steps = (batches_per_epoch * 5)

def learning_rate_fn(batch):
    lr = tf.optimizers.schedules.CosineDecayRestarts(initial_learning_rate, first_decay_steps, t_mul=2.0, m_mul=1.0, alpha=0.0, name='CosineDecayRestarts')
    return lr(batch)

lr_schedule = learning_rate_fn
batch = np.arange(1000)
learning_rate = lr_schedule(batch)
print(learning_rate.numpy())