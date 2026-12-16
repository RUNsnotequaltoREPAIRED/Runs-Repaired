import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/9b53b50632c220ccfdd3bdc738c00bd377c58cc8.p', 'rb'))
# 'causal=True' removed: unsupported by this Attention version; attention now attends over all timesteps without future masking, changing output semantics for downstream users.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)