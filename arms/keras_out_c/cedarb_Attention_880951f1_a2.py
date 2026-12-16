import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/880951f16a9685e2e0474e62eb841a66f569027b.p', 'rb'))
# NOTE: unsupported 'causal' argument removed; the layer now attends over all timesteps (no causal masking of future positions), so downstream users must not assume autoregressive/hidden-future layout semantics.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)