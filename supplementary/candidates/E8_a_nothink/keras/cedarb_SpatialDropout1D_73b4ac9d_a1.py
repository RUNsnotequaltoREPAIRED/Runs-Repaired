import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/73b4ac9d4f0f0db0932b7138aab0e94e33bc6472.p', 'rb'))

if isinstance(data, dict):
    data = {k: (v[0] if isinstance(v, list) and len(v) == 1 else v) for k, v in data.items()}
elif isinstance(data, (list, tuple)) and len(data) == 1:
    data = data[0]

tensorflow.keras.layers.SpatialDropout1D(**data)