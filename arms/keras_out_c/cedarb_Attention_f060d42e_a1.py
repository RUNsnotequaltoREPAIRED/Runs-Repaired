import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/f060d42e0fba3d92f5aaee73235b74f28a76dbb6.p', 'rb'))
# NOTE: 'causal' removed (unsupported by this Attention); attention now covers all timesteps, so downstream users requiring past-only (causal) masking must apply it themselves.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)