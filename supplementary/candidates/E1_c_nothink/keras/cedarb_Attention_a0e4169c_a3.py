import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/a0e4169c3be28c557aadab458f2250e8927a03f1.p', 'rb'))
# Removed 'causal' argument; Attention layer does not support causal masking, so no time-major/layout semantics were altered.
tensorflow.keras.layers.Attention(**data)