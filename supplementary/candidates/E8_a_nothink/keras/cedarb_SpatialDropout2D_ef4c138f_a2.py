import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ef4c138fe77285ed930e8f46dd7d9b2cfea3c8.p', 'rb'))
data = {k: (v.item() if isinstance(v, np.ndarray) and v.ndim == 0 else v) for k, v in data.items()}
if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = data['rate'].item() if data['rate'].ndim == 0 else float(np.ravel(data['rate'])[0])
tensorflow.keras.layers.SpatialDropout2D(**data)