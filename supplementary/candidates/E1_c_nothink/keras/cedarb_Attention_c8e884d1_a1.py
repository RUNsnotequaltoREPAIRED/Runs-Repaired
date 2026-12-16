import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/c8e884d1a08abf237dbf4d00192a93a38d90a809.p', 'rb'))
# 'causal' removed: unrecognized by Attention; causal masking (timestep-dependent attention) is not applied, so full (non-masked) attention over all timesteps is used downstream.
tensorflow.keras.layers.Attention(**data)