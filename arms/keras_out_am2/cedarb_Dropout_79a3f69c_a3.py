import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3f69c1b073df0a16bdb47eb1b07c4e24cffaf.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (list, tuple, np.ndarray)):
    data['rate'] = float(data['rate'][0]) if len(data['rate']) > 0 else 0.0
tensorflow.keras.layers.Dropout(**data)