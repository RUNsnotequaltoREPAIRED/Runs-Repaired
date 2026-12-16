import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/73b4ac9d4f0f0db0932b7138aab0e94e33bc6472.p', 'rb'))
if isinstance(data.get('rate'), (list, tuple)):
    data['rate'] = float(data['rate'][0]) if len(data['rate']) > 0 else 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)