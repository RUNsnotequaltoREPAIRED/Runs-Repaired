import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/152e917867c211aae3b59ae07791c9f7ffe99a98.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = float(data['rate'].flat[0])
tensorflow.keras.layers.Dropout(**data)