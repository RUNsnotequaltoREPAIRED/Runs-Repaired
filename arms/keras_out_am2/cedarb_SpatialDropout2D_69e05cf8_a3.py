import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/69e05cf8f3bd95cbb1e10e7ecf4589e4d26ad99a.p', 'rb'))
if 'rate' in data:
    data['rate'] = float(np.clip(data['rate'], 0.0, 1.0))
tensorflow.keras.layers.SpatialDropout2D(**data)