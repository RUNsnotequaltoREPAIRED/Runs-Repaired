import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a601cd82ddf6b076da22c4dccb613c213afce6c7.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (list, tuple, np.ndarray)):
    data['rate'] = float(np.asarray(data['rate']).reshape(-1)[0]) if len(np.asarray(data['rate']).reshape(-1)) > 0 else 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)