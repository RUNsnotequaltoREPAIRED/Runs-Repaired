import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b70305f6d912d1edce6974046f1b921db0268053.p', 'rb'))
data = {k: v for k, v in data.items()}
if 'rate' in data and isinstance(data['rate'], (list, tuple, np.ndarray)):
    data['rate'] = float(data['rate'][0]) if len(data['rate']) > 0 else 0.5
tensorflow.keras.layers.SpatialDropout2D(**data)