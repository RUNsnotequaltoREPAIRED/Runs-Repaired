import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/1e3ef7338dba8022cc828c18c2cf042ba3b94ddd.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (np.ndarray, list)):
    data['rate'] = float(np.array(data['rate']).item())
tensorflow.keras.layers.SpatialDropout1D(**data)