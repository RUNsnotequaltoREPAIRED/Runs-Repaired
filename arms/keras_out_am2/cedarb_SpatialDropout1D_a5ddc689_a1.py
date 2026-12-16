import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a5ddc689419c9578ae64091e294e140853a095df.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (np.ndarray, list)):
    data['rate'] = float(np.array(data['rate']).flat[0])
tensorflow.keras.layers.SpatialDropout1D(**data)