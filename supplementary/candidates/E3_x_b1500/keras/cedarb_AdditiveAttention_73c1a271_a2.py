import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/73c1a2711fcd55284dc6b6b0a5b2506889b5a422.p', 'rb'))

# Remove unrecognized keyword arguments (e.g., 'causal') not supported by AdditiveAttention
unsupported_keys = {'causal'}
filtered_data = {k: v for k, v in data.items() if k not in unsupported_keys}

tensorflow.keras.layers.AdditiveAttention(**filtered_data)