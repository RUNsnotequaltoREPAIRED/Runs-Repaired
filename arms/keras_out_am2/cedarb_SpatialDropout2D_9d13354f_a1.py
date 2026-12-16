import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/9d13354f6f576d0de606bb48886cf4e0ef74fb67.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (np.ndarray, list, tuple)):
    data['rate'] = float(np.array(data['rate']).flat[0])
tensorflow.keras.layers.SpatialDropout2D(**data)