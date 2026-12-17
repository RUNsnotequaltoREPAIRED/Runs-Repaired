import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/c8e884d1a08abf237dbf4d00192a93a38d90a809.p', 'rb'))
# Removed 'causal': causal masking semantics are not supported by this Attention layer; downstream users must apply causal masks manually
if 'causal' in data:
    del data['causal']
tensorflow.keras.layers.Attention(**data)