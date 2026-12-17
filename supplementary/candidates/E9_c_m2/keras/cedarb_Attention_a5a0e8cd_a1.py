import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/a5a0e8cde02a50c312e63fe8611ace8573e55001.p', 'rb'))
# Removed 'causal' argument: causal masking is not supported by this Attention layer version; downstream users must apply a causal mask manually via use_causal_mask or a custom mask if needed.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)