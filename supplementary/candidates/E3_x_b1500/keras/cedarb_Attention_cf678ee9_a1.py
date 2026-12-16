import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/cf678ee92b1382719c49439bdc4ffc099c1456c8.p', 'rb'))

# Attention does not accept 'causal' (it's not an init-time argument);
# keep only supported constructor arguments.
supported_kwargs = {'use_scale'}
filtered_data = {k: v for k, v in data.items() if k in supported_kwargs}

tensorflow.keras.layers.Attention(**filtered_data)