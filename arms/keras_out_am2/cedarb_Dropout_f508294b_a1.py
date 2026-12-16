import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/f508294bb8d5f662924bd9080759ffacf222c298.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = float(data['rate'].flat[0])
tensorflow.keras.layers.Dropout(**data)