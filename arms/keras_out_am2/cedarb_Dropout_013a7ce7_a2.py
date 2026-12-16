import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))
if 'seed' in data and not isinstance(data['seed'], (int, type(None))):
    data['seed'] = int(np.abs(data['seed']).sum()) if hasattr(data['seed'], 'sum') else None
tensorflow.keras.layers.Dropout(**data)