import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/73c1a2711fcd55284dc6b6b0a5b2506889b5a422.p', 'rb'))
# NOTE: 'causal' removed (unsupported by AdditiveAttention); attention is now non-causal over the time axis, so downstream layers must not assume future timesteps are masked
data.pop('causal', None)
tensorflow.keras.layers.AdditiveAttention(**data)