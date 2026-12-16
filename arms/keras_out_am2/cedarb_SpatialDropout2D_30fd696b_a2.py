import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/30fd696bdcda9f3a198c56a45624bdc8916bf0e6.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = float(data['rate'].flat[0])
elif 'rate' in data and hasattr(data['rate'], 'item'):
    data['rate'] = float(data['rate'].item())
tensorflow.keras.layers.SpatialDropout2D(**data)