import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/73c1a2711fcd55284dc6b6b0a5b2506889b5a422.p', 'rb'))

# Remove keyword arguments not supported by AdditiveAttention
import inspect

sig = inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__)
valid_params = set(sig.parameters.keys()) - {'self', 'kwargs'}
base_layer_params = {'name', 'trainable', 'dtype', 'dynamic', 'batch_input_shape', 'batch_size', 'input_shape', 'input_dim', 'input_length', 'input_dtype', 'weights', 'activity_regularizer'}
valid_params |= base_layer_params

filtered_data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.AdditiveAttention(**filtered_data)