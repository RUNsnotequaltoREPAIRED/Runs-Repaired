import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/a0e4169c3be28c557aadab458f2250e8927a03f1.p', 'rb'))
# Note: 'causal' was removed; Attention does not support a causal mask argument, so masking/causal behavior must be handled downstream (e.g. via use_causal_mask in call).
tensorflow.keras.layers.Attention(**data)