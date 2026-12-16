import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/5ff78b47d2e036bf16f62ad68b8d644f75f076a9.p', 'rb'))

# Filter out keyword arguments not supported by AdditiveAttention
supported_args = {'use_scale', 'dropout'}
filtered_data = {k: v for k, v in data.items() if k in supported_args}

tensorflow.keras.layers.AdditiveAttention(**filtered_data)