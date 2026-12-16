import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/283d67b1b6d6d369313094d8831f8397799006bb.p', 'rb'))
# Removed unsupported 'causal' argument: attention now attends over all timesteps (non-causal), so future positions are no longer masked and downstream consumers must not assume sequence-order (autoregressive) semantics.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)